"""Local flare estimation and conservative full-resolution correction for night photos."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from studio.config import MODELS_CACHE_DIR, ModelMissingError, get_device
from studio.flare_arch import FlareUformer

WEIGHTS = MODELS_CACHE_DIR / "flare7kpp.pth"
URL = "https://drive.usercontent.google.com/download?id=17AX9BJ-GS0in9Ey7vw3BVPISm67Rpzho&export=download&confirm=t"
CHECKSUM = "75f0fc77ab43703c7a9c7876621f8a651d6ce3a0cfb7c6e2377b3c8e2331b0e2"
INSTALL = "Chạy python -m scripts.download_models --flare hoặc chọn Tắt giảm lóa."


def is_available() -> bool:
    return WEIGHTS.is_file() and WEIGHTS.stat().st_size == 82_605_273


def read_model(path: Path) -> FlareUformer:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUM:
            raise ValueError("Flare7K++ checkpoint checksum mismatch")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    model = FlareUformer()
    model.load_state_dict(state, strict=True)
    return model.eval()


@lru_cache(maxsize=2)
def _load(device: str) -> FlareUformer:
    if not WEIGHTS.is_file():
        raise ModelMissingError("Thiếu trọng số Flare7K++.", code="flare_missing", hint=INSTALL)
    try:
        return read_model(WEIGHTS).to(device)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise ModelMissingError("Không nạp được mô hình Flare7K++.", code="flare_invalid", hint=INSTALL) from exc


@torch.inference_mode()
def _predict(image: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # The encoder downsamples 4 times, then partitions into 8x8 windows.
    # Pad to multiples of 128 so that a ray keeps its angle even on panoramas.
    h, w = image.shape[:2]
    scale = 512 / max(h, w)
    height, width = max(1, round(h * scale)), max(1, round(w * scale))
    rgb = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()[None] / 255
    inp = torch.nn.functional.interpolate(rgb, (height, width), mode="bilinear",
                                          align_corners=False, antialias=True)
    dy, dx = -height % 128, -width % 128
    top, left = dy // 2, dx // 2
    padded = torch.nn.functional.pad(inp, (left, dx-left, top, dy-top), mode="replicate")
    pred = _load(device)(padded.to(device))[0, :, top:top+height, left:left+width]
    pred = pred.movedim(0, -1).cpu().numpy()
    return inp[0].movedim(0, -1).numpy(), pred[:, :, :3], pred[:, :, 3:]


def _ramp(x, low, high):
    v = np.clip((x - low) / (high - low), 0, 1)
    return v * v * (3 - 2 * v)


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _line(theta: float, radius: int) -> np.ndarray:
    dx, dy = np.rint([radius * np.cos(theta), radius * np.sin(theta)]).astype(int)
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1), np.uint8)
    cv2.line(kernel, (radius - dx, radius - dy), (radius + dx, radius + dy), 1)
    return kernel


AUTO_MIN = .105
AUTO_FULL = .205


def _ridges(level: np.ndarray) -> np.ndarray:
    """Local line contrast across orientations and widths. No global angle ranking."""
    smooth = _blur(level, .75)
    response = np.zeros_like(level)
    for radius, width in ((12, 4), (23, 11)):
        detail = np.maximum(smooth - _blur(smooth, width), 0)
        for theta in np.arange(36) * (np.pi / 36):
            along = cv2.morphologyEx(detail, cv2.MORPH_OPEN, _line(theta, radius))
            np.maximum(response, along, out=response)
    return response


@dataclass
class GlareEstimate:
    # RGB corrections relative to the original, independent of the denoiser.
    halo: np.ndarray
    streak: np.ndarray
    reference: np.ndarray
    confidence: float


def estimate_maps(rgb: np.ndarray, clean: np.ndarray, flare: np.ndarray) -> GlareEstimate:
    """Transfer the predicted clean image only where both network heads agree."""
    scatter = flare.max(axis=2)
    delta = rgb - clean
    loss = np.maximum(delta.max(axis=2), 0)
    # Adapt to the floor of the predicted layer. A bright sky alone is not
    # evidence. Localised coloured ghosts can be far from a light source.
    floor = min(.12, float(np.median(scatter)))
    evidence = _blur(np.minimum(scatter, np.sqrt(loss)), 1)
    support = _ramp(evidence, floor + .035, floor + .15)
    confidence = float(np.percentile(evidence, 99.9))
    # Split elongated energy from the diffuse component. Control the two
    # independently, without subtracting the same energy twice.
    ridge = _ridges(scatter)
    ray = _blur(_ramp(ridge, .018, .10), 1.2)
    # A compact, saturated source is preserved by the learned clean head.
    # Bound the correction in case the prediction erases dark objects.
    correction = np.clip(delta, -.06, .94 * rgb) * support[..., None]
    halo = correction * (1 - ray[..., None])
    streak = correction * ray[..., None]

    # Thin rays can survive the learned reconstruction. Only subtract their
    # excess above the local background, excluding compact emitters.
    level = .55 * clean.max(axis=2) + .45 * clean.mean(axis=2)
    remaining = _ridges(level)
    sustained = _ramp(remaining, .045, .17)
    neutral = clean.min(axis=2)
    sustained_white = np.zeros_like(neutral)
    for theta in np.arange(36) * (np.pi / 36):
        opened = cv2.morphologyEx(neutral, cv2.MORPH_OPEN, _line(theta, 12))
        np.maximum(sustained_white, opened, out=sustained_white)
    compact = _ramp(neutral - sustained_white, .05, .25)
    base = cv2.morphologyEx(clean, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    excess = np.maximum(clean - _blur(base, 1), 0)
    # With a confident model, never extend the correction into unrelated
    # bright edges. A purely directional fallback is reserved for manual
    # operation when automatic detection would have abstained.
    gate = support * ray if confidence > AUTO_MIN else _ramp(remaining, .19, .32)
    streak += .74 * excess * (sustained * gate * (1 - compact))[..., None]
    return GlareEstimate(halo, streak, rgb, confidence)


def estimate(image: np.ndarray) -> GlareEstimate:
    try:
        layers = _predict(image, get_device())
    except torch.cuda.OutOfMemoryError:
        layers = _predict(image, "cpu")
    return estimate_maps(*layers)


def apply_glare(image: np.ndarray, maps: GlareEstimate, halo: float, streak: float,
                valid_pixels: np.ndarray | None = None) -> np.ndarray:
    """Transfer signed residuals without replacing denoised, unmasked detail."""
    if not halo and not streak:
        return image.copy()
    h, w = image.shape[:2]
    rgb = image.astype(np.float32) / 255
    diffuse = maps.halo if maps.halo.ndim == 3 else maps.halo[..., None]
    delta = diffuse * (halo / 100) + maps.streak * (streak / 100)
    interpolation = cv2.INTER_AREA if max(h, w) < max(delta.shape[:2]) else cv2.INTER_LINEAR
    delta = cv2.resize(delta, (w, h), interpolation=interpolation)
    reference = cv2.resize(maps.reference, (w, h), interpolation=interpolation)
    if reference.ndim == 2:
        reference = reference[..., None]
    # When the input is downsampled from the model grid, reconstruct the
    # predicted pixel directly on strong rays. The original pixel may be
    # sharper than a resampled version, leaving a bright/dark double edge.
    if interpolation == cv2.INTER_AREA:
        weight = _ramp(np.max(np.abs(delta), axis=2), .05, .25)[..., None]
        rgb = rgb + (reference - rgb) * weight * (1 - _ramp(np.abs(rgb-reference), .05, .15))
    # Keep high-resolution texture around the corrected component.
    gain = np.clip((rgb + .08) / (reference + .08), .65, 1.5)
    corrected = rgb - delta * gain
    output = np.clip(np.rint(corrected * 255), 0, 255).astype(np.uint8)
    if valid_pixels is not None:
        output[valid_pixels == 0] = image[valid_pixels == 0]
    return output


def plan(image: np.ndarray, *, mode: str, halo: float, streak: float,
         median: float, cached: GlareEstimate | None = None) -> tuple[GlareEstimate | None, dict]:
    """Gate on local scatter, independent of the shadow-lift exposure setting."""
    info = {"mode": mode, "halo": 0., "streak": 0., "status": "off"}
    if mode == "off" or (halo == 0 and streak == 0):
        return cached, info
    # Cheap bypass for uniformly lit frames. Even a high-key frame can contain
    # local glare, so median brightness alone must never veto detection.
    if mode == "auto" and median >= 92 and image.max() < 215:
        info["status"] = "bright"
        return cached, info
    maps = cached if cached is not None else estimate(image)
    scale = float(_ramp(maps.confidence, AUTO_MIN, AUTO_FULL)) if mode == "auto" else 1.
    info["confidence"] = round(maps.confidence, 4)
    info["halo"] = round(halo * scale, 1)
    info["streak"] = round(streak * scale, 1)
    info["status"] = "applied" if info["halo"] or info["streak"] else "weak"
    return maps, info
