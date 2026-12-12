"""Module 2.2: illumination normalization and uneven-background correction.

The functions in this module operate on ``uint8`` BGR (or single-channel
grayscale) arrays and always return an array of the exact same shape and dtype.
Background estimation is deliberately conservative: only *non-dark* pixels
participate in the smooth background field so sand grains and other dark
particles are not folded into the illumination estimate.

Public API
----------
``normalize_illumination(image, cfg, method=None)``
    Apply one normalization method and return an :class:`IlluminationResult`.

``compare_illumination_methods(image, cfg)``
    Run every supported method and return ``{method: IlluminationResult}``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from .config import IlluminationConfig
from .models import IlluminationResult

# Canonical method order used by :func:`compare_illumination_methods`.
SUPPORTED_METHODS: Tuple[str, ...] = (
    "gaussian",
    "morphological",
    "clahe_l",
    "none",
)

_METHOD_ALIASES: Dict[str, str] = {
    "gaussian": "gaussian",
    "gaussian_blur": "gaussian",
    "gaussianblur": "gaussian",
    "morphological": "morphological",
    "morphology": "morphological",
    "morph": "morphological",
    "clahe_l": "clahe_l",
    "clahe-l": "clahe_l",
    "clahe": "clahe_l",
    "lab_clahe": "clahe_l",
    "none": "none",
    "identity": "none",
    "off": "none",
}

# Maximum gain applied by flat-field division. Larger gains are a sign that a
# genuine bright object (not shading) was mistaken for background.
_MAX_GAIN = 4.0
_MIN_GAIN = 0.2
# Values above this level are compressed smoothly instead of hard-clipped so
# highlight detail survives normalization.
_HIGHLIGHT_SHOULDER = 235.0
_UNIFORMITY_TILES = 8


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected a numpy array, got {type(image)!r}")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image, got shape {image.shape!r}")
    if image.ndim == 3 and image.shape[2] not in (1, 3):
        raise ValueError(
            f"Expected 1 or 3 channels, got shape {image.shape!r}"
        )


def _resolve_method(method: str | None) -> str:
    name = str(method or "none").strip().lower()
    canonical = _METHOD_ALIASES.get(name)
    if canonical is None:
        raise ValueError(
            f"Unsupported illumination method {method!r}; "
            f"expected one of {', '.join(SUPPORTED_METHODS)}"
        )
    return canonical


def _squeeze(image: np.ndarray) -> np.ndarray:
    """Return a 2D view for single-channel 3D inputs, otherwise ``image``."""

    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    return image


def _restore_shape(result: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Cast to ``uint8`` and force the original ``(H, W, C)`` shape."""

    out = np.asarray(result)
    if template.ndim == 3:
        if out.ndim == 2:
            out = out[:, :, None]
        if template.shape[2] == 3 and out.shape[2] == 1:
            out = cv2.cvtColor(out[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif template.shape[2] == 1 and out.shape[2] == 3:
            out = out[:, :, :1]
    elif out.ndim == 3:
        out = out[:, :, 0]
    out = np.clip(out, 0, 255).astype(np.uint8, copy=False)
    if out.shape != template.shape:
        out = out.reshape(template.shape)
    return out


def _gray_u8(image: np.ndarray) -> np.ndarray:
    work = _squeeze(image)
    if work.ndim == 3:
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    else:
        gray = work
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _luminance(background: np.ndarray) -> np.ndarray:
    bg = np.asarray(background, dtype=np.float32)
    if bg.ndim == 3:
        return (
            0.114 * bg[:, :, 0] + 0.587 * bg[:, :, 1] + 0.299 * bg[:, :, 2]
        )
    return bg


def _soft_highlight(values: np.ndarray) -> np.ndarray:
    """Smoothly compress values above ``_HIGHLIGHT_SHOULDER`` to <= 255."""

    out = np.asarray(values, dtype=np.float32).copy()
    span = 254.0 - _HIGHLIGHT_SHOULDER
    over = out > _HIGHLIGHT_SHOULDER
    if np.any(over):
        out[over] = _HIGHLIGHT_SHOULDER + span * np.tanh(
            (out[over] - _HIGHLIGHT_SHOULDER) / span
        )
    return out


def _apply_flat_field(
    image: np.ndarray,
    background: np.ndarray,
    target_level: float,
) -> np.ndarray:
    """Divide out ``background`` with a single luminance gain (keeps colour)."""

    work = _squeeze(image).astype(np.float32)
    bg_lum = np.maximum(_luminance(background), 1.0)
    target = float(np.clip(target_level, 1.0, 255.0))
    gain = np.clip(target / bg_lum, _MIN_GAIN, _MAX_GAIN)
    if work.ndim == 3:
        corrected = work * gain[:, :, None]
    else:
        corrected = work * gain
    corrected = _soft_highlight(corrected)
    return np.clip(corrected, 0.0, 255.0).astype(np.uint8)


def _normalized_gaussian(
    values: np.ndarray,
    mask: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Mask-aware Gaussian blur (normalized convolution)."""

    values_f = np.asarray(values, dtype=np.float32)
    mask_f = np.asarray(mask, dtype=np.float32)
    kept = values_f[mask_f > 0.5]
    if kept.size == 0:
        kept = values_f.reshape(-1, values_f.shape[-1]) if values_f.ndim == 3 else values_f.reshape(-1)
    if kept.ndim == 2:
        fallback = kept.mean(axis=0)
    else:
        fallback = np.array([kept.mean()], dtype=np.float32)

    if values_f.ndim == 3:
        numerator = cv2.GaussianBlur(values_f * mask_f[:, :, None], (0, 0), sigma)
        weight = cv2.GaussianBlur(mask_f, (0, 0), sigma)
        smooth = numerator / np.maximum(weight, 1e-4)[:, :, None]
        support = np.clip(weight / 0.05, 0.0, 1.0)[:, :, None]
        fallback = fallback.reshape(1, 1, -1)
    else:
        numerator = cv2.GaussianBlur(values_f * mask_f, (0, 0), sigma)
        weight = cv2.GaussianBlur(mask_f, (0, 0), sigma)
        smooth = numerator / np.maximum(weight, 1e-4)
        support = np.clip(weight / 0.05, 0.0, 1.0)
        fallback = fallback.reshape(1, 1)
    return smooth * support + fallback * (1.0 - support)


def _gaussian_background(
    image: np.ndarray,
    cfg: IlluminationConfig,
) -> np.ndarray:
    """Dark-excluded smooth background field via normalized Gaussian blur."""

    work = _squeeze(image)
    h, w = work.shape[:2]
    percentile = float(np.clip(cfg.dark_exclusion_percentile, 0.0, 99.0))
    sigma = max(float(cfg.gaussian_sigma), 1.0)

    if min(h, w) >= 512:
        scale = 0.25
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        small = cv2.resize(work, (sw, sh), interpolation=cv2.INTER_AREA)
        gray_s = _gray_u8(small).astype(np.float32)
        sigma_s = max(1.5, sigma * scale)
        coarse_sigma_s = float(np.clip(sigma_s / 4.0, 1.5, max(2.0, min(gray_s.shape) / 8.0)))
        coarse_s = cv2.GaussianBlur(gray_s, (0, 0), coarse_sigma_s)
        ratio_s = gray_s / np.maximum(coarse_s, 1.0)
        threshold = float(np.percentile(ratio_s, percentile))
        mask_s = (ratio_s > threshold).astype(np.float32)
        if not np.any(mask_s > 0.5):
            mask_s = np.ones_like(gray_s, dtype=np.float32)
        bg_small = _normalized_gaussian(small, mask_s, sigma_s)
        return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    gray = _gray_u8(image).astype(np.float32)
    # Compare each pixel with a coarse local background so that dark particles
    # are excluded *locally*: a globally-dark (shaded) region still contributes
    # to the illumination estimate instead of being masked out wholesale.
    coarse_sigma = float(np.clip(sigma / 4.0, 2.0, max(2.0, min(gray.shape) / 8.0)))
    coarse = cv2.GaussianBlur(gray, (0, 0), coarse_sigma)
    ratio = gray / np.maximum(coarse, 1.0)
    threshold = float(np.percentile(ratio, percentile))
    mask = (ratio > threshold).astype(np.float32)
    if not np.any(mask > 0.5):
        # Degenerate/flat image: fall back to using every pixel.
        mask = np.ones_like(gray, dtype=np.float32)
    return _normalized_gaussian(work, mask, sigma)


def _morphological_background(
    image: np.ndarray,
    cfg: IlluminationConfig,
) -> np.ndarray:
    """Closing/opening background estimate followed by smoothing."""

    ksize = max(3, int(cfg.morph_kernel_size))
    if ksize % 2 == 0:
        ksize += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    work = _squeeze(image)
    if work.dtype != np.uint8:
        work = np.clip(work, 0, 255).astype(np.uint8)

    closed = cv2.morphologyEx(work, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
    sigma = max(1.0, ksize / 6.0)
    return cv2.GaussianBlur(opened.astype(np.float32), (0, 0), sigma)


def _background_uniformity(gray: np.ndarray) -> float:
    """Return ``1 - CV`` of tile medians (1.0 == perfectly uniform)."""

    gray = np.asarray(gray, dtype=np.float32)
    h, w = gray.shape[:2]
    if h < 2 or w < 2:
        return 0.0
    tiles = max(1, min(_UNIFORMITY_TILES, h, w))
    tile_h = max(1, h // tiles)
    tile_w = max(1, w // tiles)
    medians = [
        float(np.median(gray[y : y + tile_h, x : x + tile_w]))
        for y in range(0, h, tile_h)
        for x in range(0, w, tile_w)
        if gray[y : y + tile_h, x : x + tile_w].size > 0
    ]
    arr = np.asarray(medians, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    mean = float(arr.mean())
    if mean <= 1e-6:
        return 0.0
    cv = float(arr.std()) / mean
    return float(np.clip(1.0 - cv, 0.0, 1.0))


def _clahe_apply(gray: np.ndarray, cfg: IlluminationConfig) -> np.ndarray:
    tiles = tuple(max(1, int(v)) for v in cfg.clahe_tile_grid_size)
    clahe = cv2.createCLAHE(
        clipLimit=max(0.01, float(cfg.clahe_clip_limit)),
        tileGridSize=tiles,
    )
    return clahe.apply(gray)


def _empty_result(method: str, image: np.ndarray) -> IlluminationResult:
    return IlluminationResult(
        method=method,
        image=image.copy(),
        background_map=None,
        params={"empty_image": True},
        background_uniformity_before=0.0,
        background_uniformity_after=0.0,
    )


def normalize_illumination(
    image: np.ndarray,
    cfg: IlluminationConfig,
    method: str | None = None,
) -> IlluminationResult:
    """Normalize uneven illumination while preserving dimensions and dtype.

    Parameters
    ----------
    image:
        ``uint8`` BGR or grayscale image.
    cfg:
        Module 2 :class:`IlluminationConfig`.
    method:
        Optional per-call override; defaults to ``cfg.method``. Supported
        values are ``gaussian``, ``morphological``, ``clahe_l`` and ``none``.
    """

    _validate_image(image)
    canonical = _resolve_method(method if method is not None else cfg.method)
    if image.size == 0:
        return _empty_result(canonical, image)

    gray_before = _gray_u8(image)
    uniformity_before = _background_uniformity(gray_before)
    background_map: np.ndarray | None = None
    params: Dict[str, object] = {"method": canonical}

    if canonical == "gaussian":
        background = _gaussian_background(image, cfg)
        output = _apply_flat_field(image, background, cfg.target_background_level)
        background_map = np.clip(background, 0, 255).astype(np.uint8)
        params.update(
            {
                "gaussian_sigma": float(cfg.gaussian_sigma),
                "dark_exclusion_percentile": float(cfg.dark_exclusion_percentile),
                "target_background_level": float(cfg.target_background_level),
            }
        )
    elif canonical == "morphological":
        background = _morphological_background(image, cfg)
        output = _apply_flat_field(image, background, cfg.target_background_level)
        background_map = np.clip(background, 0, 255).astype(np.uint8)
        params.update(
            {
                "morph_kernel_size": int(cfg.morph_kernel_size),
                "target_background_level": float(cfg.target_background_level),
            }
        )
    elif canonical == "clahe_l":
        work = _squeeze(image)
        if work.ndim == 3:
            lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
            lightness, a_chan, b_chan = cv2.split(lab)
            lightness = _clahe_apply(lightness, cfg)
            output = cv2.cvtColor(
                cv2.merge([lightness, a_chan, b_chan]), cv2.COLOR_LAB2BGR
            )
        else:
            output = _clahe_apply(work, cfg)
        params.update(
            {
                "clahe_clip_limit": float(cfg.clahe_clip_limit),
                "clahe_tile_grid_size": list(cfg.clahe_tile_grid_size),
            }
        )
    else:  # none
        output = image.copy()
        params["identity"] = True

    restored = _restore_shape(output, image)
    uniformity_after = _background_uniformity(_gray_u8(restored))
    return IlluminationResult(
        method=canonical,
        image=restored,
        background_map=background_map,
        params=params,
        background_uniformity_before=uniformity_before,
        background_uniformity_after=uniformity_after,
    )


def compare_illumination_methods(
    image: np.ndarray,
    cfg: IlluminationConfig,
) -> Dict[str, IlluminationResult]:
    """Run every supported illumination method for side-by-side comparison."""

    _validate_image(image)
    return {name: normalize_illumination(image, cfg, method=name) for name in SUPPORTED_METHODS}


__all__ = [
    "SUPPORTED_METHODS",
    "compare_illumination_methods",
    "normalize_illumination",
]
