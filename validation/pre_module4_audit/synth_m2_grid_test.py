"""Independent synthetic test suite for Module 2 grid suppression & particle preservation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.enhancement.config import load_enhancement_settings
from src.enhancement.contrast import enhance_contrast
from src.enhancement.denoising import denoise_image
from src.enhancement.grid_detection import detect_grid
from src.enhancement.grid_suppression import suppress_grid
from src.enhancement.illumination import normalize_illumination
from src.enhancement.metrics import compute_detail_preservation_metrics


def build_synthetic_grid_with_particles(seed: int = 42):
    rng = np.random.default_rng(seed)
    h, w = 900, 700
    # Uneven warm paper background
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vignette = 205.0 - 22.0 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    noise = rng.normal(0.0, 2.2, size=(h, w)).astype(np.float32)
    paper = np.stack([vignette - 8.0 + noise, vignette - 2.0 + noise, vignette + 3.0 + noise], axis=-1)
    clean_paper = np.clip(paper, 0, 255).astype(np.uint8)

    # 7x9 grid lines (blue-gray rulings ~2-3 px wide)
    with_grid = clean_paper.copy()
    grid_gt = np.zeros((h, w), dtype=bool)
    h_ys = np.linspace(14, h - 14, 10).round().astype(int)
    v_xs = np.linspace(11, w - 11, 8).round().astype(int)
    for y in h_ys:
        cv2.line(with_grid, (0, int(y)), (w - 1, int(y)), (135, 118, 98), thickness=2)
        grid_gt[max(0, y - 1) : min(h, y + 2), :] = True
    for x in v_xs:
        cv2.line(with_grid, (int(x), 0), (int(x), h - 1), (135, 118, 98), thickness=2)
        grid_gt[:, max(0, x - 1) : min(w, x + 2)] = True

    # Corner blue '+' fiducials
    for cy in (h_ys[0], h_ys[-1]):
        for cx in (v_xs[0], v_xs[-1]):
            cv2.line(with_grid, (int(cx) - 9, int(cy)), (int(cx) + 9, int(cy)), (210, 80, 40), 2)
            cv2.line(with_grid, (int(cx), int(cy) - 9), (int(cx), int(cy) + 9), (210, 80, 40), 2)

    img = with_grid.copy()
    away_mask = np.zeros((h, w), dtype=bool)
    small_mask = np.zeros((h, w), dtype=bool)
    crossing_mask = np.zeros((h, w), dtype=bool)
    neutral_crossing_mask = np.zeros((h, w), dtype=bool)

    # 1) Particles away from grid lines (medium warm-brown + dark mineral grains)
    for cx, cy, r, col in [
        (150, 150, 10, (58, 98, 152)),
        (250, 250, 8, (65, 68, 74)),
        (350, 350, 12, (72, 118, 175)),
        (450, 450, 7, (50, 84, 130)),
        (550, 550, 9, (110, 128, 148)),
    ]:
        cv2.circle(img, (cx, cy), r, col, -1)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(m, (cx, cy), r, 255, -1)
        away_mask |= m > 0

    # 2) Small 1-3 px grains (away from grid)
    for idx in range(25):
        sx = int(50 + (idx * 61) % 600)
        sy = int(60 + (idx * 79) % 780)
        if np.any(grid_gt[max(0, sy - 6) : min(h, sy + 7), max(0, sx - 6) : min(w, sx + 7)]):
            continue
        r = 1 if idx % 2 == 0 else 2
        col = (68, 95, 138) if idx % 3 else (75, 78, 82)
        cv2.circle(img, (sx, sy), r, col, -1)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(m, (sx, sy), r, 255, -1)
        small_mask |= m > 0

    # 3) Chromatic/warm grains crossing horizontal, vertical, and intersection grid lines
    for cx, cy, rx, ry, col in [
        (240, int(h_ys[2]), 11, 8, (55, 105, 165)),
        (int(v_xs[3]), 330, 8, 11, (62, 112, 170)),
        (int(v_xs[5]), int(h_ys[5]), 12, 10, (48, 92, 148)),
        (420, int(h_ys[7]), 6, 5, (70, 110, 155)),
    ]:
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, col, -1)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(m, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        crossing_mask |= m > 0

    # 4) Neutral gray quartz/dark grains (low chroma) crossing grid lines
    for cx, cy, rx, ry, col in [
        (160, int(h_ys[4]), 7, 6, (82, 84, 86)),
        (int(v_xs[2]), 520, 4, 4, (88, 90, 92)),
        (int(v_xs[4]), int(h_ys[6]), 3, 3, (92, 94, 96)),
    ]:
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, col, -1)
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(m, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        neutral_crossing_mask |= m > 0

    all_particles = away_mask | small_mask | crossing_mask | neutral_crossing_mask
    bg_grid_only = grid_gt & (~cv2.dilate(all_particles.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    return clean_paper, img, grid_gt, bg_grid_only, away_mask, small_mask, crossing_mask, neutral_crossing_mask


def run_test():
    settings = load_enhancement_settings(REPO_ROOT / "config" / "enhancement.yaml")
    clean_paper, img, grid_gt, bg_grid_only, away_mask, small_mask, crossing_mask, neutral_crossing_mask = build_synthetic_grid_with_particles()

    illum = normalize_illumination(img, settings.illumination)
    den = denoise_image(illum.image, settings.denoising)
    con = enhance_contrast(den.image, settings.contrast)
    grid = detect_grid(con.image_bgr, settings.grid_detection)
    supp = suppress_grid(con.image_bgr, grid, settings.grid_suppression)

    before_g = cv2.cvtColor(con.image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    after_g = cv2.cvtColor(supp.suppressed_image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    orig_g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Compare metrics as computed by pipeline (contrast vs suppressed) vs real (original vs suppressed)
    m_pipeline = compute_detail_preservation_metrics(con.image_bgr, supp.suppressed_image, grid.combined_mask)
    m_real = compute_detail_preservation_metrics(img, supp.suppressed_image, grid.combined_mask)

    # Background-only grid attenuation
    paper_non_grid = (~grid_gt) & (~(away_mask | small_mask | crossing_mask | neutral_crossing_mask))
    bg_level_before = float(np.median(before_g[paper_non_grid]))
    bg_level_after = float(np.median(after_g[paper_non_grid]))
    grid_def_before = float(np.mean(np.maximum(0.0, bg_level_before - before_g[bg_grid_only])))
    grid_def_after = float(np.mean(np.maximum(0.0, bg_level_after - after_g[bg_grid_only])))
    grid_attenuation_pct = 100.0 * (1.0 - grid_def_after / max(1e-6, grid_def_before))

    # Particle preservation (intensity drop relative to local paper background before vs after suppression)
    def particle_stats(mask: np.ndarray, name: str):
        # Measure contrast retention inside particle AND on the exact grid-intersection slice
        c_before = np.maximum(0.0, bg_level_before - before_g[mask])
        c_after = np.maximum(0.0, bg_level_after - after_g[mask])
        retained_ratio = float(np.mean(c_after) / max(1e-6, np.mean(c_before)))
        erased_frac = float(np.mean(c_after < 0.5 * np.mean(c_before))) if np.any(mask) else 0.0
        on_grid = mask & grid_gt
        if np.any(on_grid):
            og_before = np.maximum(0.0, bg_level_before - before_g[on_grid])
            og_after = np.maximum(0.0, bg_level_after - after_g[on_grid])
            og_ret = float(np.mean(og_after) / max(1e-6, np.mean(og_before)))
            og_erased_pct = 100.0 * float(np.mean(og_after < 8.0))
        else:
            og_ret = None
            og_erased_pct = None
        prot_cov = float(np.mean(grid.particle_protection_mask[mask] > 0)) if np.any(mask) else 0.0
        eff_over_particle = float(np.mean(supp.effective_mask[mask] > 0)) if np.any(mask) else 0.0
        return {
            "name": name,
            "pixel_count": int(np.count_nonzero(mask)),
            "contrast_retained_ratio": round(retained_ratio, 4),
            "on_grid_pixel_count": int(np.count_nonzero(on_grid)),
            "on_grid_contrast_retained_ratio": round(og_ret, 4) if og_ret is not None else None,
            "on_grid_erased_pct": round(og_erased_pct, 2) if og_erased_pct is not None else None,
            "protection_mask_coverage": round(prot_cov, 4),
            "suppression_effective_overlap": round(eff_over_particle, 4),
        }

    # Check if bilateral denoising smeared small 1-3 px particles vs original
    small_orig_c = float(np.mean(np.maximum(0.0, float(np.median(orig_g[paper_non_grid])) - orig_g[small_mask])))
    small_after_c = float(np.mean(np.maximum(0.0, bg_level_after - after_g[small_mask])))

    out = {
        "grid_lines_detected": {"h": len(grid.horizontal_positions), "v": len(grid.vertical_positions), "conf": round(grid.overall_confidence, 4)},
        "grid_attenuation_pct": round(grid_attenuation_pct, 2),
        "grid_deficit_before": round(grid_def_before, 2),
        "grid_deficit_after": round(grid_def_after, 2),
        "pipeline_metrics_contrast_vs_suppressed": {k: round(v, 5) for k, v in m_pipeline.items()},
        "real_metrics_original_vs_suppressed": {k: round(v, 5) for k, v in m_real.items()},
        "small_grain_contrast_orig_vs_final": {
            "orig_mean_drop": round(small_orig_c, 2),
            "final_mean_drop": round(small_after_c, 2),
            "ratio": round(small_after_c / max(1e-6, small_orig_c), 4),
        },
        "particle_groups": [
            particle_stats(away_mask, "medium_away_from_grid"),
            particle_stats(small_mask, "small_1_2px_away"),
            particle_stats(crossing_mask, "chromatic_crossing_grid"),
            particle_stats(neutral_crossing_mask, "neutral_low_chroma_crossing_grid"),
        ],
    }
    out_path = REPO_ROOT / "validation" / "pre_module4_audit" / "synth_m2_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run_test()
