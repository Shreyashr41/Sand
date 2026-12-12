"""Module 2.3: conservative denoising with detail-preservation metrics.

All filters operate on ``uint8`` BGR (or grayscale) images and return an array
of the exact same shape and dtype. The default ``bilateral`` filter is tuned
conservatively so 1-3 px sand-grain boundaries survive: ``sigma_color`` is kept
small enough that genuine grain edges are treated as edges rather than noise.

Public API
----------
``denoise_image(image, cfg, method=None)``
    Apply one denoising method and return a :class:`DenoiseResult`.

``compare_denoising_methods(image, cfg)``
    Run every supported method and return ``{method: DenoiseResult}``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from .config import DenoisingConfig
from .models import DenoiseResult

SUPPORTED_METHODS: Tuple[str, ...] = (
    "bilateral",
    "gaussian",
    "median",
    "nlm",
    "none",
)

_METHOD_ALIASES: Dict[str, str] = {
    "bilateral": "bilateral",
    "bilateral_filter": "bilateral",
    "gaussian": "gaussian",
    "gaussian_blur": "gaussian",
    "gaussianblur": "gaussian",
    "median": "median",
    "median_blur": "median",
    "nlm": "nlm",
    "non_local_means": "nlm",
    "nlmeans": "nlm",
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
            f"Unsupported denoising method {method!r}; "
            f"expected one of {', '.join(SUPPORTED_METHODS)}"
        )
    return canonical


def _squeeze(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    return image


def _restore_shape(result: np.ndarray, template: np.ndarray) -> np.ndarray:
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


def _gray_float(image: np.ndarray) -> np.ndarray:
    work = _squeeze(image)
    if work.ndim == 3:
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    else:
        gray = work
    return np.asarray(gray, dtype=np.float32)


def _odd_ksize(value: int, minimum: int = 3) -> int:
    ksize = max(int(minimum), int(value))
    if ksize % 2 == 0:
        ksize += 1
    return ksize


def _noise_level(image: np.ndarray) -> float:
    """Robust high-pass noise estimate (1.4826 * MAD of the Laplacian)."""

    if image.size == 0:
        return 0.0
    gray = _gray_float(image)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    median = float(np.median(laplacian))
    mad = float(np.median(np.abs(laplacian - median)))
    return float(1.4826 * mad)


def _gradient_energy(image: np.ndarray) -> float:
    if image.size == 0:
        return 0.0
    gray = _gray_float(image)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)))


def _edge_retention(before: np.ndarray, after: np.ndarray) -> float:
    energy_before = _gradient_energy(before)
    if energy_before <= 1e-6:
        return 1.0
    energy_after = _gradient_energy(after)
    return float(np.clip(energy_after / energy_before, 0.0, 1.0))


def _empty_result(method: str, image: np.ndarray) -> DenoiseResult:
    return DenoiseResult(
        method=method,
        image=image.copy(),
        params={"empty_image": True},
        noise_level_before=0.0,
        noise_level_after=0.0,
        edge_retention=1.0,
    )


def _apply_filter(
    work: np.ndarray,
    cfg: DenoisingConfig,
    method: str,
) -> np.ndarray:
    """Apply ``method`` to a 2D or 3-channel work image."""

    if method == "bilateral":
        d = int(cfg.bilateral_d)
        if d <= 0:
            d = _odd_ksize(int(round(float(cfg.bilateral_sigma_space) * 1.5)))
        elif d % 2 == 0:
            d += 1
        return cv2.bilateralFilter(
            work,
            d,
            float(cfg.bilateral_sigma_color),
            float(cfg.bilateral_sigma_space),
        )

    if method == "gaussian":
        ksize = _odd_ksize(cfg.gaussian_ksize)
        return cv2.GaussianBlur(work, (ksize, ksize), float(cfg.gaussian_sigma))

    if method == "median":
        return cv2.medianBlur(work, _odd_ksize(cfg.median_ksize))

    if method == "nlm":
        template = _odd_ksize(cfg.nlm_template_window)
        search = _odd_ksize(cfg.nlm_search_window)
        if work.ndim == 3:
            return cv2.fastNlMeansDenoisingColored(
                work,
                None,
                float(cfg.nlm_h),
                float(cfg.nlm_h_color),
                template,
                search,
            )
        return cv2.fastNlMeansDenoising(
            work, None, float(cfg.nlm_h), template, search
        )

    return work.copy()


def denoise_image(
    image: np.ndarray,
    cfg: DenoisingConfig,
    method: str | None = None,
) -> DenoiseResult:
    """Denoise ``image`` while preserving dimensions, dtype, and fine detail.

    ``method`` overrides ``cfg.method`` for a single call. Supported methods:
    ``bilateral``, ``gaussian``, ``median``, ``nlm`` and ``none``.
    """

    _validate_image(image)
    canonical = _resolve_method(method if method is not None else cfg.method)
    if image.size == 0:
        return _empty_result(canonical, image)

    noise_before = _noise_level(image)
    work = _squeeze(image).copy()
    filtered = _apply_filter(work, cfg, canonical)
    output = _restore_shape(filtered, image)
    noise_after = _noise_level(output)

    params: Dict[str, object] = {"method": canonical}
    if canonical == "bilateral":
        params.update(
            {
                "bilateral_d": int(cfg.bilateral_d),
                "bilateral_sigma_color": float(cfg.bilateral_sigma_color),
                "bilateral_sigma_space": float(cfg.bilateral_sigma_space),
            }
        )
    elif canonical == "gaussian":
        params.update(
            {
                "gaussian_ksize": _odd_ksize(cfg.gaussian_ksize),
                "gaussian_sigma": float(cfg.gaussian_sigma),
            }
        )
    elif canonical == "median":
        params.update({"median_ksize": _odd_ksize(cfg.median_ksize)})
    elif canonical == "nlm":
        params.update(
            {
                "nlm_h": float(cfg.nlm_h),
                "nlm_h_color": float(cfg.nlm_h_color),
                "nlm_template_window": _odd_ksize(cfg.nlm_template_window),
                "nlm_search_window": _odd_ksize(cfg.nlm_search_window),
            }
        )
    else:
        params["identity"] = True

    return DenoiseResult(
        method=canonical,
        image=output,
        params=params,
        noise_level_before=noise_before,
        noise_level_after=noise_after,
        edge_retention=_edge_retention(image, output),
    )


def compare_denoising_methods(
    image: np.ndarray,
    cfg: DenoisingConfig,
) -> Dict[str, DenoiseResult]:
    """Run every supported denoising method for side-by-side comparison."""

    _validate_image(image)
    return {name: denoise_image(image, cfg, method=name) for name in SUPPORTED_METHODS}


__all__ = [
    "SUPPORTED_METHODS",
    "compare_denoising_methods",
    "denoise_image",
]
