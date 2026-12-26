"""Prefetch and verify pretrained weights for Intelligent Media Restoration Studio."""

from __future__ import annotations

import argparse
import shutil
import zipfile
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Callable, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
MODELS_CACHE_DIR = PROJECT_ROOT / "models_cache"
DNCNN_URL = "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_color_blind.pth"
DNCNN_PATH = MODELS_CACHE_DIR / "dncnn_color_blind.pth"
DNCNN_MIN_BYTES = 2_500_000

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
SIGLIP_MODEL_ID = "google/siglip-base-patch16-256-multilingual"

T = TypeVar("T")


def _with_retries(label: str, fn: Callable[[], T], max_attempts: int = 5, delay_sec: float = 3.0) -> T:
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[WARN] {label} failed on attempt {attempt}/{max_attempts}: {exc}", flush=True)
            if attempt < max_attempts:
                time.sleep(delay_sec)
    raise RuntimeError(f"{label} failed after {max_attempts} attempts: {last_err}") from last_err


def download_dncnn() -> Path:
    import torch
    from studio.restoration import DnCNN

    def verify(path: Path) -> None:
        model = DnCNN()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)

    MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if DNCNN_PATH.exists() and DNCNN_PATH.stat().st_size >= DNCNN_MIN_BYTES:
        try:
            verify(DNCNN_PATH)
            print(f"[OK] DnCNN weights verified: {DNCNN_PATH}", flush=True)
            return DNCNN_PATH
        except Exception as exc:
            print(f"[WARN] Invalid DnCNN weights, downloading replacement: {exc}", flush=True)

    def _fetch() -> Path:
        print(f"[1/3] Downloading DnCNN color blind weights from {DNCNN_URL} ...", flush=True)
        tmp_path = DNCNN_PATH.with_suffix(".pth.tmp")
        urllib.request.urlretrieve(DNCNN_URL, tmp_path)
        size = tmp_path.stat().st_size
        if size < DNCNN_MIN_BYTES:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded DnCNN file too small ({size} bytes).")
        verify(tmp_path)
        tmp_path.replace(DNCNN_PATH)
        print(f"[OK] Saved {DNCNN_PATH} ({size:,} bytes)", flush=True)
        return DNCNN_PATH

    return _with_retries("DnCNN download", _fetch)


def download_restormer() -> Path:
    from studio.restormer import URL, WEIGHTS, read_model

    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if WEIGHTS.is_file():
        try:
            read_model(WEIGHTS)
            print(f"[OK] Restormer Real Denoising verified: {WEIGHTS}")
            return WEIGHTS
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"[WARN] Invalid local Restormer checkpoint: {exc}")

    def fetch() -> Path:
        with tempfile.TemporaryDirectory(dir=WEIGHTS.parent) as temp:
            target = Path(temp) / WEIGHTS.name
            print(f"Downloading Restormer Real Denoising from {URL}", flush=True)
            urllib.request.urlretrieve(URL, target)
            read_model(target)
            target.replace(WEIGHTS)
            print(f"[OK] Verified and saved {WEIGHTS}")
            return WEIGHTS

    return _with_retries("Restormer download", fetch)


def download_flare() -> Path:
    from studio.glare import URL, WEIGHTS, read_model

    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    if WEIGHTS.is_file():
        try:
            read_model(WEIGHTS)
            print(f"[OK] Flare7K++ verified: {WEIGHTS}")
            return WEIGHTS
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"[WARN] Invalid local Flare7K++ checkpoint: {exc}")

    def fetch() -> Path:
        with tempfile.TemporaryDirectory(dir=WEIGHTS.parent) as temp:
            archive = Path(temp) / "flare.zip"
            target = Path(temp) / WEIGHTS.name
            print("Downloading official Flare7K++ checkpoint", flush=True)
            with urllib.request.urlopen(URL, timeout=120) as src, archive.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            with zipfile.ZipFile(archive) as z:
                if z.getinfo("net_g_last.pth").file_size != 82_605_273:
                    raise ValueError("Unexpected Flare7K++ checkpoint size")
                with z.open("net_g_last.pth") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            read_model(target)
            target.replace(WEIGHTS)
            print(f"[OK] Verified and saved {WEIGHTS}")
            return WEIGHTS

    return _with_retries("Flare7K++ download", fetch)


def download_depth_model() -> None:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    def _fetch() -> None:
        print(f"[2/3] Prefetching Depth model: {DEPTH_MODEL_ID} ...", flush=True)
        AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID)
        print(f"[OK] Depth model ready: {DEPTH_MODEL_ID}", flush=True)

    _with_retries("Depth-Anything-V2-Small download", _fetch)


def download_siglip_model() -> None:
    from transformers import AutoModel, AutoProcessor

    def _fetch() -> None:
        print(f"[3/3] Prefetching Multilingual Vision-Language model: {SIGLIP_MODEL_ID} ...", flush=True)
        AutoProcessor.from_pretrained(SIGLIP_MODEL_ID)
        AutoModel.from_pretrained(SIGLIP_MODEL_ID)
        print(f"[OK] SigLIP model ready: {SIGLIP_MODEL_ID}", flush=True)

    _with_retries("Multilingual-SigLIP download", _fetch)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restormer", action="store_true", help="Only install optional Restormer Real Denoising")
    parser.add_argument("--flare", action="store_true", help="Install optional Flare7K++ for glare reduction")
    args = parser.parse_args()
    if args.restormer:
        download_restormer()
    if args.flare:
        download_flare()
    if args.restormer or args.flare:
        return 0
    download_dncnn()
    download_depth_model()
    download_siglip_model()
    print("\nAll 3 pretrained models downloaded and verified successfully.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
