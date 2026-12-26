"""Offline RGB inference for the official Restormer Real Denoising checkpoint."""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch

from studio.config import MODELS_CACHE_DIR, ModelMissingError, get_device
from studio.restormer_arch import Restormer

WEIGHTS = MODELS_CACHE_DIR / "real_denoising.pth"
URL = "https://github.com/swz30/Restormer/releases/download/v1.0/real_denoising.pth"
CHECKSUM = "4cae18bed8a291b9a5deeeab48756bbe6f61fcf7f31a4cca0969b24608601387"
INSTALL = "Chạy python -m scripts.download_models --restormer để tải trọng số, hoặc bỏ chọn Restormer."


def is_available() -> bool:
    return WEIGHTS.is_file() and WEIGHTS.stat().st_size == 104_611_957


def read_model(path: Path) -> Restormer:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUM:
            raise ValueError("Restormer checkpoint checksum mismatch")
        stream.seek(0)
        weights = torch.load(stream, map_location="cpu", weights_only=True)
    model = Restormer(LayerNorm_type="BiasFree")
    model.load_state_dict(weights["params"], strict=True)
    return model.eval()


@lru_cache(maxsize=2)
def _load(device: str) -> Restormer:
    if not WEIGHTS.is_file():
        raise ModelMissingError("Chưa có trọng số Restormer.", code="restormer_missing", hint=INSTALL)
    try:
        model = read_model(WEIGHTS)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise ModelMissingError("Trọng số Restormer không hợp lệ.", code="restormer_invalid", hint=INSTALL) from exc
    return model.to(device=device, memory_format=torch.channels_last)


def _starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    # Spread windows evenly in units of eight to keep pixel-unshuffle phases aligned.
    count = (length - tile + tile - overlap - 1) // (tile - overlap)
    return [round(i * (length - tile) / (8 * count)) * 8 for i in range(count + 1)]


def _taper(n: int, overlap: int) -> np.ndarray:
    edge = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1))
    return np.minimum(edge / (overlap + 1), 1).astype(np.float32)


@torch.inference_mode()
def _tiled(image: np.ndarray, model: torch.nn.Module, device: str, tile: int = 160,
           overlap: int = 24) -> np.ndarray:
    """Blend overlapping RGB predictions without rescaling the input or storing all tiles."""
    h, w = image.shape[:2]
    padded = np.pad(image, ((0, -h % 8), (0, -w % 8), (0, 0)), mode="reflect")
    height, width = padded.shape[:2]
    sums = np.zeros(padded.shape, np.float32)
    norm = np.zeros((height, width, 1), np.float32)
    weight = np.outer(_taper(min(height, tile), overlap), _taper(min(width, tile), overlap))[..., None]
    for y in _starts(height, tile, overlap):
        for x in _starts(width, tile, overlap):
            box = np.s_[y:y + tile, x:x + tile]
            inp = torch.from_numpy(padded[box]).to(device=device, dtype=torch.float32).div_(255)
            pred = model(inp.permute(2, 0, 1).unsqueeze(0))
            sums[box] += pred[0].permute(1, 2, 0).cpu().numpy() * weight
            norm[box] += weight
    result = sums[:h, :w] / norm[:h, :w]
    return np.clip(np.rint(result * 255), 0, 255).astype(np.uint8)


def denoise(image: np.ndarray, valid_pixels: np.ndarray | None = None) -> np.ndarray:
    device = get_device()
    try:
        result = _tiled(image, _load(device), device)
    except torch.cuda.OutOfMemoryError:
        result = _tiled(image, _load("cpu"), "cpu")
    if valid_pixels is not None:
        invalid = ~valid_pixels.astype(bool)
        result[invalid] = image[invalid]
    return result
