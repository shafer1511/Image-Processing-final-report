"""Step 3: Relative depth estimation (Depth-Anything-V2-Small) and soft-mask portrait bokeh."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from studio.config import DEPTH_MODEL_ID, ModelMissingError, get_device

_DEPTH_CACHE: dict[str, tuple[Any, Any]] = {}


def is_depth_model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(DEPTH_MODEL_ID, "model.safetensors")
        return isinstance(found, str)
    except Exception:  # noqa: BLE001
        return False


def _load_depth_model(device: str) -> tuple[Any, Any]:
    if device in _DEPTH_CACHE:
        return _DEPTH_CACHE[device]
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, dtype=dtype)
        model.eval()
        model.to(device)
        _DEPTH_CACHE[device] = (processor, model)
        return processor, model
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ModelMissingError(
            f"Không thể nạp mô hình ước lượng độ sâu '{DEPTH_MODEL_ID}': {exc}",
            code="depth_model_missing",
        ) from exc


@dataclass
class DepthEffectResult:
    effect_image: np.ndarray
    depth_vis: np.ndarray
    soft_mask_vis: np.ndarray
    boundary_vis: np.ndarray
    soft_mask: np.ndarray


def _normalize_depth(depth: np.ndarray) -> np.ndarray:
    """Normalize relative depth robustly using [2%, 98%] percentiles with min/max fallback."""
    d = np.asarray(depth, dtype=np.float32)
    p_lo, p_hi = np.percentile(d, [2.0, 98.0])
    p_lo_f, p_hi_f = float(p_lo), float(p_hi)
    if p_hi_f - p_lo_f >= 1e-6:
        return np.clip((d - p_lo_f) / (p_hi_f - p_lo_f), 0.0, 1.0).astype(np.float32)
    d_min = float(d.min())
    d_max = float(d.max())
    if d_max - d_min < 1e-6:
        return np.full(d.shape, 0.5, dtype=np.float32)
    return np.clip((d - d_min) / (d_max - d_min), 0.0, 1.0).astype(np.float32)


def suggest_focus_threshold(depth_map: np.ndarray) -> float:
    """Suggest a focus threshold using Otsu clustering clamped to [p20, p85] and slider bounds."""
    d = np.clip(np.asarray(depth_map, dtype=np.float32), 0.0, 1.0)
    depth_u8 = np.clip(np.round(d * 255.0), 0, 255).astype(np.uint8)
    hist = np.bincount(depth_u8.ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
    otsu_norm = 0.5
    if total > 0.0:
        bins = np.arange(256, dtype=np.float64)
        w0 = np.cumsum(hist)
        w1 = total - w0
        sum_all = float(np.dot(bins, hist))
        sum0 = np.cumsum(bins * hist)
        denom = w0 * w1
        valid = denom > 0.0
        if np.any(valid):
            var_between = np.zeros(256, dtype=np.float64)
            var_between[valid] = (total * sum0[valid] - sum_all * w0[valid]) ** 2 / denom[valid]
            max_var = float(var_between.max())
            # Average tied maxima so flat valleys between discrete clusters split at the midpoint.
            best_bins = np.flatnonzero(var_between >= max_var * (1.0 - 1e-12))
            otsu_norm = float(best_bins.mean()) / 255.0
    lo, hi = np.percentile(d, [20.0, 85.0])
    clamped = float(np.clip(otsu_norm, float(lo), float(hi)))
    return float(np.clip(clamped, 0.15, 0.85))


def estimate_depth(image: np.ndarray) -> np.ndarray:
    """Estimate relative depth normalized to float32 [0.0, 1.0] (1.0 = nearest foreground)."""
    h, w = image.shape[:2]
    pil_img = Image.fromarray(image, mode="RGB")
    device = get_device()

    def _run_on(dev: str) -> np.ndarray:
        processor, model = _load_depth_model(dev)
        inputs = processor(images=pil_img, return_tensors="pt")
        dtype = torch.float16 if dev == "cuda" else torch.float32
        inputs = {
            k: v.to(device=dev, dtype=dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            outputs = model(**inputs)
            pred = outputs.predicted_depth
            if pred.ndim == 3:
                pred = pred.unsqueeze(1)
            resized = F.interpolate(pred.float(), size=(h, w), mode="bicubic", align_corners=False)
            depth = resized.squeeze().cpu().numpy().astype(np.float32)
        return _normalize_depth(depth)

    try:
        return _run_on(device)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _run_on("cpu")


def _build_soft_mask(
    depth_map: np.ndarray,
    focus_threshold: float,
    feather_width: float,
    invert_focus: bool,
) -> np.ndarray:
    thresh = float(np.clip(focus_threshold, 0.05, 0.95))
    width = float(np.clip(feather_width, 0.02, 0.50))
    low = thresh - width * 0.5
    raw_alpha = np.clip((depth_map - low) / width, 0.0, 1.0).astype(np.float32)
    if invert_focus:
        raw_alpha = 1.0 - raw_alpha
    # Edge-preserving feather smoothing so transitions stay soft without jagged halos
    refined = cv2.bilateralFilter(raw_alpha, d=9, sigmaColor=0.25, sigmaSpace=9.0)
    refined = cv2.GaussianBlur(refined, (5, 5), sigmaX=1.2)
    return np.clip(refined, 0.0, 1.0).astype(np.float32)


def _build_subject_soft_mask(
    subject_mask: np.ndarray,
    feather_width: float,
    invert_focus: bool,
) -> np.ndarray:
    subj = np.clip(np.asarray(subject_mask, dtype=np.float32), 0.0, 1.0)
    alpha = np.clip((subj - 0.12) / 0.76, 0.0, 1.0).astype(np.float32)
    if invert_focus:
        alpha = 1.0 - alpha
    base_sigma = max(0.65, min(alpha.shape[:2]) / 600.0)
    sigma = base_sigma * (0.5 + float(np.clip(feather_width, 0.02, 0.50)) * 2.5)
    refined = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(refined, 0.0, 1.0).astype(np.float32)


def _filter_small_components(mask_u8: np.ndarray, min_area: int) -> np.ndarray:
    """Remove tiny isolated foreground islands and fill tiny background holes."""
    num_fg, labels_fg, stats_fg, _ = cv2.connectedComponentsWithStats(
        (mask_u8 > 0).astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros_like(mask_u8)
    for idx in range(1, num_fg):
        if stats_fg[idx, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels_fg == idx] = 255

    num_bg, labels_bg, stats_bg, _ = cv2.connectedComponentsWithStats(
        (cleaned == 0).astype(np.uint8), connectivity=8
    )
    for idx in range(1, num_bg):
        if stats_bg[idx, cv2.CC_STAT_AREA] < min_area:
            cleaned[labels_bg == idx] = 255
    return np.ascontiguousarray(cleaned, dtype=np.uint8)


def _render_boundary_overlay(
    image: np.ndarray,
    depth_map: np.ndarray,
    soft_mask: np.ndarray,
) -> np.ndarray:
    del depth_map  # Signature preserved for compatibility; avoid noisy stray depth edges.
    h, w = image.shape[:2]
    img_f = image.astype(np.float32)
    focus = np.clip(soft_mask, 0.0, 1.0)[..., None]
    tint = np.array([15.0, 23.0, 42.0], dtype=np.float32)
    bg_dim = img_f * 0.40 + tint * 0.22
    out = np.clip(np.round(img_f * focus + bg_dim * (1.0 - focus)), 0, 255).astype(np.uint8)

    binary = (soft_mask >= 0.5).astype(np.uint8) * 255
    ksize = min(7, max(3, (min(h, w) // 180) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    min_area = max(48, int(0.0008 * h * w))
    cleaned = _filter_small_components(cleaned, min_area)

    thick = max(2, min(h, w) // 320)
    pad = thick + 8
    padded = cv2.copyMakeBorder(cleaned, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    contours, _ = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if contours:
        shifted = [cnt - np.array([[[pad, pad]]], dtype=cnt.dtype) for cnt in contours]
        halo_layer = out.copy()
        cv2.drawContours(halo_layer, shifted, -1, (10, 18, 32), thickness=thick + 2, lineType=cv2.LINE_AA)
        out = cv2.addWeighted(halo_layer, 0.50, out, 0.50, 0)
        cv2.drawContours(out, shifted, -1, (34, 211, 238), thickness=thick, lineType=cv2.LINE_AA)
    return out


def _apply_portrait_bokeh(
    image: np.ndarray,
    soft_mask: np.ndarray,
    blur_strength: float,
    bg_desaturate: float,
    depth_map: np.ndarray | None = None,
) -> np.ndarray:
    strength = float(np.clip(blur_strength, 0.0, 40.0))
    desat = float(np.clip(bg_desaturate, 0.0, 0.90))
    if strength <= 0.1 and desat <= 0.001:
        return image.copy()

    img_f = image.astype(np.float32)
    bg_f = img_f.copy()

    if strength > 0.1:
        sigma_mid = max(0.6, strength * 0.30)
        sigma_far = max(1.2, strength * 0.68)
        bg_mask = (1.0 - soft_mask).astype(np.float32)
        bg_weighted = img_f * bg_mask[..., None]

        def _norm_blur(sigma: float) -> np.ndarray:
            num = cv2.GaussianBlur(bg_weighted, (0, 0), sigmaX=sigma, sigmaY=sigma)
            den = cv2.GaussianBlur(bg_mask, (0, 0), sigmaX=sigma, sigmaY=sigma)[..., None]
            return np.where(den > 1e-4, num / np.maximum(den, 1e-4), img_f)

        mid_blur = _norm_blur(sigma_mid)
        far_blur = _norm_blur(sigma_far)
        if depth_map is not None:
            depth_far = np.clip(1.0 - depth_map, 0.0, 1.0)[..., None]
            bg_f = mid_blur * (1.0 - depth_far) + far_blur * depth_far
            dist_weight = 0.55 + 0.45 * depth_far
            bg_f = bg_f * dist_weight + img_f * (1.0 - dist_weight)
        else:
            # Progressive bokeh: deeper background transitions smoothly from mid_blur -> far_blur
            far_weight = np.clip((0.55 - soft_mask) / 0.55, 0.0, 1.0)[..., None]
            bg_f = mid_blur * (1.0 - far_weight) + far_blur * far_weight

    if desat > 0.001:
        luma = (0.299 * bg_f[..., 0] + 0.587 * bg_f[..., 1] + 0.114 * bg_f[..., 2])[..., None]
        bg_f = bg_f * (1.0 - desat) + luma * desat

    alpha = soft_mask[..., None]
    composited = img_f * alpha + bg_f * (1.0 - alpha)
    return np.clip(np.round(composited), 0, 255).astype(np.uint8)


def apply_depth_effect(
    image: np.ndarray,
    depth_map: np.ndarray,
    blur_strength: float = 15.0,
    focus_threshold: float = 0.50,
    feather_width: float = 0.18,
    invert_focus: bool = False,
    bg_desaturate: float = 0.15,
    subject_mask: np.ndarray | None = None,
) -> DepthEffectResult:
    """Generate depth visualization, soft mask, object boundary, and depth-aware portrait image."""
    if depth_map.shape[:2] != image.shape[:2]:
        depth_map = cv2.resize(depth_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

    depth_norm = np.clip(depth_map.astype(np.float32), 0.0, 1.0)
    if subject_mask is not None:
        subj = subject_mask
        if subj.shape[:2] != image.shape[:2]:
            subj = cv2.resize(subj.astype(np.float32), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        soft_mask = _build_subject_soft_mask(
            subj,
            feather_width=feather_width,
            invert_focus=invert_focus,
        )
        bokeh_depth: np.ndarray | None = depth_norm
    else:
        soft_mask = _build_soft_mask(
            depth_norm,
            focus_threshold=focus_threshold,
            feather_width=feather_width,
            invert_focus=invert_focus,
        )
        bokeh_depth = None

    depth_u8 = np.clip(np.round(depth_norm * 255.0), 0, 255).astype(np.uint8)
    depth_vis = cv2.cvtColor(cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    mask_u8 = np.clip(np.round(soft_mask * 255.0), 0, 255).astype(np.uint8)
    soft_mask_vis = np.stack([mask_u8, mask_u8, mask_u8], axis=-1)

    boundary_vis = _render_boundary_overlay(image, depth_norm, soft_mask)
    effect_image = _apply_portrait_bokeh(
        image,
        soft_mask=soft_mask,
        blur_strength=blur_strength,
        bg_desaturate=bg_desaturate,
        depth_map=bokeh_depth,
    )

    return DepthEffectResult(
        effect_image=effect_image,
        depth_vis=depth_vis,
        soft_mask_vis=soft_mask_vis,
        boundary_vis=boundary_vis,
        soft_mask=soft_mask,
    )
