"""Tests for Step 3: Depth-Anything-V2 relative depth estimation & portrait bokeh."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from studio.depth_effects import (
    DepthEffectResult,
    _normalize_depth,
    _render_boundary_overlay,
    apply_depth_effect,
    estimate_depth,
    suggest_focus_threshold,
)
from studio.image_io import load_rgb_image


def test_estimate_depth_normalized_range(samples_dir: Path) -> None:
    img = load_rgb_image(samples_dir / "astronaut_3view" / "clean_gt.png")
    depth = estimate_depth(img)

    assert depth.shape == img.shape[:2]
    assert depth.dtype == np.float32
    assert float(depth.min()) >= 0.0
    assert float(depth.max()) <= 1.0
    assert float(depth.std()) > 0.05


def test_apply_depth_effect_produces_soft_mask_boundaries_and_variable_blur(
    samples_dir: Path,
) -> None:
    img = load_rgb_image(samples_dir / "astronaut_3view" / "clean_gt.png")
    depth = estimate_depth(img)

    res_zero = apply_depth_effect(
        img,
        depth,
        blur_strength=0.0,
        focus_threshold=0.50,
        feather_width=0.18,
        bg_desaturate=0.0,
    )
    res_strong = apply_depth_effect(
        img,
        depth,
        blur_strength=24.0,
        focus_threshold=0.50,
        feather_width=0.18,
        bg_desaturate=0.20,
    )

    assert isinstance(res_strong, DepthEffectResult)
    for arr in (
        res_strong.effect_image,
        res_strong.depth_vis,
        res_strong.soft_mask_vis,
        res_strong.boundary_vis,
    ):
        assert arr.shape == img.shape
        assert arr.dtype == np.uint8

    # Soft mask must have smooth transition zone values between 0.05 and 0.95
    mid_pixels = np.sum((res_strong.soft_mask > 0.05) & (res_strong.soft_mask < 0.95))
    assert mid_pixels > 50, "Soft mask lacks feathered transition pixels."

    # Zero blur + zero desat should closely match original image
    assert np.mean(np.abs(res_zero.effect_image.astype(np.float32) - img.astype(np.float32))) < 1.0

    # Strong blur should reduce high-frequency detail in background while keeping foreground sharp
    fg_region = res_strong.soft_mask > 0.95
    bg_region = res_strong.soft_mask < 0.05
    assert np.any(fg_region) and np.any(bg_region)

    fg_diff = np.mean(
        np.abs(res_strong.effect_image[fg_region].astype(np.float32) - img[fg_region].astype(np.float32))
    )
    bg_diff = np.mean(
        np.abs(res_strong.effect_image[bg_region].astype(np.float32) - img[bg_region].astype(np.float32))
    )
    assert fg_diff < 5.0
    assert bg_diff > fg_diff + 2.0

    # Laplacian variance on background drops when blurred
    orig_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur_gray = cv2.cvtColor(res_strong.effect_image, cv2.COLOR_RGB2GRAY)
    lap_orig = cv2.Laplacian(orig_gray, cv2.CV_64F)[bg_region].var()
    lap_blur = cv2.Laplacian(blur_gray, cv2.CV_64F)[bg_region].var()
    assert lap_blur < lap_orig * 0.7


def test_normalize_depth_percentile_robust_to_outliers() -> None:
    rng = np.random.default_rng(7)
    arr = rng.uniform(10.0, 20.0, size=(100, 100)).astype(np.float32)
    arr[0, 0] = 1000.0

    norm = _normalize_depth(arr)
    assert norm.dtype == np.float32
    assert float(norm.min()) >= 0.0
    assert float(norm.max()) <= 1.0
    assert float(norm.std()) > 0.2
    assert 0.35 <= float(np.median(norm)) <= 0.65

    flat = np.full((32, 32), 42.0, dtype=np.float32)
    assert np.all(_normalize_depth(flat) == 0.5)


def test_suggest_focus_threshold_bimodal_and_clamped() -> None:
    bimodal = np.full((100, 100), 0.2, dtype=np.float32)
    bimodal[:, 50:] = 0.85
    thresh = suggest_focus_threshold(bimodal)
    assert isinstance(thresh, float)
    assert 0.35 <= thresh <= 0.70

    constant_low = np.zeros((64, 64), dtype=np.float32)
    constant_high = np.ones((64, 64), dtype=np.float32)
    assert 0.15 <= suggest_focus_threshold(constant_low) <= 0.85
    assert 0.15 <= suggest_focus_threshold(constant_high) <= 0.85


def test_portrait_bokeh_prevents_foreground_color_bleeding() -> None:
    img = np.full((160, 160, 3), (0, 0, 80), dtype=np.uint8)
    depth = np.zeros((160, 160), dtype=np.float32)
    img[50:110, 50:110] = (255, 0, 0)
    depth[50:110, 50:110] = 1.0

    res = apply_depth_effect(
        img,
        depth,
        blur_strength=24.0,
        focus_threshold=0.50,
        feather_width=0.04,
        bg_desaturate=0.0,
    )

    fg_box = np.zeros((160, 160), dtype=np.uint8)
    fg_box[50:110, 50:110] = 255
    near_ring = cv2.dilate(fg_box, np.ones((25, 25), np.uint8)) > 0
    bg_near = near_ring & (res.soft_mask < 0.01)
    assert np.any(bg_near)
    assert float(res.effect_image[..., 0][bg_near].max()) < 10.0


def test_boundary_overlay_dims_background_hides_border_and_filters_speckles() -> None:
    img = np.full((200, 240, 3), 180, dtype=np.uint8)
    depth = np.zeros((200, 240), dtype=np.float32)
    # Strong depth discontinuity strictly inside the unselected background.
    depth[:, 40:80] = 0.8

    soft_mask = np.zeros((200, 240), dtype=np.float32)
    # Foreground rectangle touching bottom and right frame edges.
    soft_mask[80:, 100:] = 1.0
    # Tiny 3x3 isolated foreground speckle that should be filtered out.
    soft_mask[20:23, 20:23] = 1.0

    vis = _render_boundary_overlay(img, depth, soft_mask)
    assert vis.shape == img.shape
    assert vis.dtype == np.uint8

    fg_mean = float(vis[110:180, 130:220].mean())
    bg_mean = float(vis[10:60, 100:200].mean())
    assert fg_mean > bg_mean + 40.0

    # No cyan outline hugging the outer frame borders where foreground touches the viewport edge.
    bottom_border = vis[199, 120:220].astype(np.int16)
    right_border = vis[100:180, 239].astype(np.int16)
    assert int((bottom_border[:, 2] - bottom_border[:, 0]).max()) < 40
    assert int((right_border[:, 2] - right_border[:, 0]).max()) < 40

    # Internal foreground/background cut must draw crisp cyan pixels.
    internal_cut = vis[78:83, 120:220]
    cyan_cut = (internal_cut[..., 0] < 90) & (internal_cut[..., 1] > 160) & (internal_cut[..., 2] > 180)
    assert np.any(cyan_cut)

    # Tiny 3x3 speckle must not produce any cyan contour pixels.
    speckle_zone = vis[15:28, 15:28]
    cyan_speckle = (speckle_zone[..., 0] < 90) & (speckle_zone[..., 1] > 160) & (speckle_zone[..., 2] > 180)
    assert not np.any(cyan_speckle)

    # Background depth discontinuity must not produce stray violet Canny(depth) edges.
    depth_zone = vis[10:60, 38:43].astype(np.int16)
    violet_marks = (depth_zone[..., 0] > depth_zone[..., 1] + 20) & (depth_zone[..., 2] > depth_zone[..., 1] + 40)
    assert not np.any(violet_marks)
