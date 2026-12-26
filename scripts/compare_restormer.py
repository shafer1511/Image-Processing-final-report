"""Benchmark three denoisers on identical real images without touching the source tree."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from studio.alignment import align_and_stitch
from studio.config import MAX_WORKING_DIM, PROJECT_ROOT, get_device
from studio.image_io import load_rgb_image, save_rgb_image
from studio.photo_restore import restore_photo
from studio.restoration import restore_image
from studio.restormer import denoise


def resolve_view(root: Path, name: str) -> Path:
    path = root / name
    if not path.is_file():
        matches = [p for p in path.parent.rglob("*") if p.is_file() and p.name == path.name]
        if len(matches) != 1:
            raise ValueError(f"Expected one matching input for {name}, found {len(matches)}")
        path = matches[0]
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unexpected input outside {root}")
    return path


def describe(image: np.ndarray, original: np.ndarray) -> dict:
    y = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return {"median_y": float(np.median(y)),
            "mean_abs_change": round(float(cv2.absdiff(image, original).mean()), 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/real_photos/manifest.json")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "dist/restormer_comparison")
    args = parser.parse_args()
    root = args.manifest.resolve().parent
    if args.out.resolve().is_relative_to(root):
        parser.error("Choose an output directory outside the input dataset.")
    args.out.mkdir(exist_ok=False, parents=True)
    report = {}
    for scene in reversed(json.loads(args.manifest.read_text(encoding="utf8"))["scenes"]):
        key = scene["id"]
        if not key or not key.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Invalid scene ID")
        paths = [resolve_view(root, name) for name in scene["views"]]
        aligned = align_and_stitch([load_rgb_image(p, max_dim=MAX_WORKING_DIM) for p in paths])
        if aligned.merged_image is None:
            raise ValueError(f"Alignment rejected for {key}")
        folder = args.out / key
        folder.mkdir()
        image, valid = aligned.merged_image, aligned.valid_pixels
        print(f"{key} {image.shape} on {get_device()}", flush=True)
        result = restore_image(image, valid_pixels=valid)
        assert np.array_equal(image, result.degraded_image)
        start = perf_counter()
        photo, _ = restore_photo(image, mode="denoise", valid_pixels=valid)
        filtered = perf_counter()
        restored = denoise(image, valid_pixels=valid)
        end = perf_counter()
        auto, info = restore_photo(image, valid_pixels=valid)
        bright, _ = restore_photo(restored, strength=0, shadows=info["applied_shadows"],
                                  mode="night", valid_pixels=valid)
        images = {"input": image, "dncnn": result.deep_image, "adaptive": photo,
                  "restormer": restored, "auto": auto, "restormer_lift": bright}
        for method, rgb in images.items():
            save_rgb_image(rgb, folder / f"{method}.png")
        timing = {"dncnn": round(result.deep_ms / 1000, 3), "adaptive": round(filtered - start, 3),
                  "restormer": round(end - filtered, 3)}
        report[key] = {"title": scene["title"], "device": get_device(), "status": aligned.status,
                       "inputs": [p.relative_to(root).as_posix() for p in paths],
                       "size": list(image.shape[:2][::-1]), "seconds": timing, "lighting": info,
                       "images": {k: describe(rgb, image) for k, rgb in images.items()}}
        (args.out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        print(timing, flush=True)


if __name__ == "__main__":
    main()
