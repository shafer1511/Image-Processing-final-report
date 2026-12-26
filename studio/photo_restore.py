"""Offline, edge-aware denoising and shadow recovery for camera photos."""

from __future__ import annotations

import cv2
import numpy as np


def _local_wiener(channel: np.ndarray, sigma: np.ndarray, strength: float) -> np.ndarray:
    """Suppress low-energy detail at two scales, preserving edges with high local variance."""
    if strength == 0:
        return channel
    result = channel.copy()
    current = channel
    for radius, factor in ((1.0, 1.0), (2.3, .58)):
        smooth = cv2.GaussianBlur(current, (0, 0), radius)
        band = current - smooth
        energy = cv2.boxFilter(band * band, -1, (5, 5))
        noise = (sigma * strength * factor) ** 2
        # Limit attenuation so repeated texture does not collapse to a flat patch.
        result -= band * (.94 * noise / (energy + noise + 1e-6))
        current = smooth
    return result


def _lift_shadows(rgb: np.ndarray, y: np.ndarray, amount: float) -> np.ndarray:
    """Estimate illumination at low resolution and boost shadows without clipping lights."""
    h, w = y.shape
    small = cv2.resize(y, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    illumination = cv2.bilateralFilter(small, 9, 32, 4)
    illumination = cv2.resize(illumination, (w, h), interpolation=cv2.INTER_LINEAR)
    # Use the existing pixel value as well as its surround to avoid halos.
    level = np.clip((.6 * y + .4 * illumination) / 255, 0, 1)
    peak = np.max(rgb, axis=2)
    level = np.maximum(level, .8 * np.clip(peak / 255, 0, 1))
    gain = (1 - level) ** 2 / (.46 + 2 * level)
    gain *= np.clip(y / 16, 0, 1) * (1 + .18 * np.tanh((y - illumination) / 16))
    # Smoothly taper the gain at the brightest channel, preserving saturated signs.
    headroom = np.maximum(255 - peak, 0)
    boost = gain * amount
    boost *= headroom / (headroom + boost * peak + 1e-4)
    return rgb * (1 + boost[..., None])


def restore_photo(image: np.ndarray, *, mode: str = "auto", strength: float = 55,
                  shadows: float = 65, valid_pixels: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Filter luma/chroma separately. Auto lighting is driven by the valid scene median."""
    if mode not in ("auto", "denoise", "night"):
        raise ValueError("Unknown photo mode")
    y, cr, cb = cv2.split(cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2YCrCb))
    valid = np.asarray(valid_pixels, dtype=bool) if valid_pixels is not None else np.ones(y.shape, bool)
    median = float(np.median(y[valid])) if valid.any() else 0.
    weight = {"auto": float(np.clip((92 - median) / 48, 0, 1)), "night": 1., "denoise": 0.}[mode]
    lift = float(np.clip(shadows, 0, 100)) * weight
    amount = float(np.clip(strength, 0, 100)) / 55
    # Estimate fine-scale noise from the high-pass median absolute deviation.
    kernel = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]) / 6
    residual = cv2.filter2D(y, -1, kernel)
    estimate = float(np.median(np.abs(residual[valid]))) / .67449 if valid.any() else 0.
    sigma = np.clip(estimate, 1, 16) + 1.4 + 2.1 * np.exp(-y / 65)
    luminance = _local_wiener(y, sigma, amount)
    chroma = [_local_wiener(ch, sigma * 1.65, amount) for ch in (cr, cb)]
    rgb = cv2.cvtColor(cv2.merge((luminance, *chroma)), cv2.COLOR_YCrCb2RGB)
    if lift:
        rgb = _lift_shadows(rgb, luminance, lift / 65)
    output = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    output[~valid] = image[~valid]
    return output, {"mode": mode, "median_luma": round(median, 2), "applied_shadows": round(lift, 1)}
