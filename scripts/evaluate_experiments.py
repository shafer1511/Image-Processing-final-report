"""Run extended quantitative experiments (4-stage benchmark + 8-scene SigLIP semantic evaluation)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
from skimage import data as skdata

from studio.alignment import align_and_stitch
from studio.config import (
    DEPTH_MODEL_ID,
    SAMPLES_DIR,
    SIGLIP_MODEL_ID,
    get_device,
    get_device_info,
)
from studio.depth_effects import _load_depth_model, apply_depth_effect, estimate_depth
from studio.image_io import load_rgb_image, resize_max_dim
from studio.restoration import _denoise_baseline, _denoise_dncnn, _load_dncnn, restore_image
from studio.semantic_archive import SemanticArchive, SiglipEmbedder

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "examples_output" / "verified"
MAIN_SAMPLE_IDS = ["astronaut_3view", "coffee_2view", "rocket_single", "cat_single"]

DEPTH_PARAMS = {
    "blur_strength": 16.0,
    "focus_threshold": 0.50,
    "feather_width": 0.18,
    "invert_focus": False,
    "bg_desaturate": 0.15,
}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _load_manifest_samples() -> dict[str, dict[str, Any]]:
    manifest = json.loads((SAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in manifest.get("samples", [])}


def _to_rgb_uint8(arr: np.ndarray, max_dim: int = 768) -> tuple[np.ndarray, bool]:
    """Ensure 3-channel uint8 RGB image, returning (rgb_array, converted_from_grayscale)."""
    converted = False
    img = np.asarray(arr)
    if img.ndim == 2:
        converted = True
        if img.dtype == np.bool_:
            img = img.astype(np.uint8) * 255
        elif np.issubdtype(img.dtype, np.floating):
            img = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).astype(np.uint8)
        img = np.stack([img, img, img], axis=-1)
    else:
        if img.shape[2] == 4:
            img = img[..., :3]
        img = np.clip(img, 0, 255).astype(np.uint8)
    return resize_max_dim(img, max_dim=max_dim), converted


def _add_sensor_noise(img: np.ndarray, rng: np.random.Generator, sigma: float = 18.0) -> np.ndarray:
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def _warmup_models(embedder: SiglipEmbedder) -> dict[str, float]:
    """Load pretrained models once before per-scene inference benchmarking."""
    device = get_device()

    t0 = time.perf_counter()
    _load_dncnn(device)
    dncnn_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t1 = time.perf_counter()
    _load_depth_model(device)
    depth_load_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    t2 = time.perf_counter()
    embedder._load(device)
    siglip_load_ms = round((time.perf_counter() - t2) * 1000.0, 2)

    return {
        "dncnn_ms": dncnn_load_ms,
        "depth_anything_ms": depth_load_ms,
        "siglip_ms": siglip_load_ms,
    }


def _build_extended_offline_scenes(rng: np.random.Generator) -> list[dict[str, Any]]:
    """Build 4 additional offline scenes from skimage.data (zero network access)."""
    specs = [
        {
            "scene_id": "ext_hubble_deep_field",
            "title": "Ảnh mở rộng: Trường sâu Hubble với các thiên hà",
            "loader": skdata.hubble_deep_field,
            "source_credit": "NASA/ESA Hubble Deep Field, Public Domain (via skimage.data.hubble_deep_field)",
            "noise_sigma": 18.0,
        },
        {
            "scene_id": "ext_retina",
            "title": "Ảnh mở rộng: Ảnh đáy mắt võng mạc mạch máu",
            "loader": skdata.retina,
            "source_credit": "STARE Retinal Fundus Dataset, CC0/Public (via skimage.data.retina)",
            "noise_sigma": 18.0,
        },
        {
            "scene_id": "ext_camera",
            "title": "Ảnh mở rộng: Nhiếp ảnh gia cầm máy ảnh ngoài trời",
            "loader": skdata.camera,
            "source_credit": "Classic Cameraman photograph, grayscale converted to 3-channel RGB (via skimage.data.camera)",
            "noise_sigma": 18.0,
        },
        {
            "scene_id": "ext_coins",
            "title": "Ảnh mở rộng: Các đồng xu Hy Lạp cổ",
            "loader": skdata.coins,
            "source_credit": "Ancient Greek coins photograph, grayscale converted to 3-channel RGB (via skimage.data.coins)",
            "noise_sigma": 18.0,
        },
    ]

    built: list[dict[str, Any]] = []
    for spec in specs:
        raw = spec["loader"]()
        native_shape = list(raw.shape)
        native_channels = 1 if raw.ndim == 2 else int(raw.shape[2])
        clean_rgb, converted = _to_rgb_uint8(raw, max_dim=768)
        noisy_rgb = _add_sensor_noise(clean_rgb, rng, sigma=spec["noise_sigma"])

        # Run REAL DnCNN restoration + REAL Depth Anything V2 (NEVER use clean GT as restored!)
        rest = restore_image(
            noisy_rgb,
            clean_gt=clean_rgb,
            baseline_method="nlm",
            baseline_strength=10.0,
        )
        restored_img = rest.deep_image.copy()
        depth_map = estimate_depth(restored_img)
        effect = apply_depth_effect(restored_img, depth_map, **DEPTH_PARAMS)

        built.append(
            {
                "scene_id": spec["scene_id"],
                "title": spec["title"],
                "group": "extended_offline",
                "source_credit": spec["source_credit"],
                "native_shape": native_shape,
                "native_channels": native_channels,
                "converted_from_grayscale": converted,
                "image_size": [int(restored_img.shape[1]), int(restored_img.shape[0])],
                "noise_sigma": float(spec["noise_sigma"]),
                "restoration_source": "deep",
                "restoration_metrics": rest.metrics,
                "restored_img": restored_img,
                "depth_effect_img": effect.effect_image.copy(),
            }
        )
    return built


def _run_part_a_samples(
    samples_by_id: dict[str, dict[str, Any]],
    embedder: SiglipEmbedder,
    model_load_ms: dict[str, float],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Benchmark all 4 non-error scenes in data/samples/ across Steps 1-4 on real models."""
    scene_reports: list[dict[str, Any]] = []
    scene_artifacts: dict[str, dict[str, Any]] = {}

    for sid in MAIN_SAMPLE_IDS:
        sample = samples_by_id[sid]
        views = [load_rgb_image(SAMPLES_DIR / rel) for rel in sample["views"]]
        clean_gt = load_rgb_image(SAMPLES_DIR / sample["clean_gt"])

        # --- Step 1: Alignment & Stitching ---
        t1 = time.perf_counter()
        alignment = align_and_stitch(views, detector="sift")
        step1_ms = round((time.perf_counter() - t1) * 1000.0, 2)
        if alignment.merged_image is None:
            raise RuntimeError(f"Unexpected alignment rejection for sample '{sid}': {alignment.reason}")

        # --- Step 2: Restoration (degraded, bilateral=10, nlm=10, deep=DnCNN) ---
        t_nlm_call = time.perf_counter()
        res_nlm = restore_image(
            alignment.merged_image,
            clean_gt=clean_gt,
            baseline_method="nlm",
            baseline_strength=10.0,
            valid_pixels=alignment.valid_pixels,
        )
        nlm_call_ms = round((time.perf_counter() - t_nlm_call) * 1000.0, 2)

        t_bilat_call = time.perf_counter()
        res_bilat = restore_image(
            alignment.merged_image,
            clean_gt=clean_gt,
            baseline_method="bilateral",
            baseline_strength=10.0,
            valid_pixels=alignment.valid_pixels,
        )
        bilat_call_ms = round((time.perf_counter() - t_bilat_call) * 1000.0, 2)

        if res_nlm.metrics is None or res_bilat.metrics is None:
            raise RuntimeError(f"Expected PSNR/SSIM metrics for sample '{sid}' with clean_gt.")

        # Measure isolated per-method runtimes on the exact degraded image
        t_b = time.perf_counter()
        _denoise_baseline(res_nlm.degraded_image, method="bilateral", strength=10.0)
        bilateral_ms = round((time.perf_counter() - t_b) * 1000.0, 2)

        t_n = time.perf_counter()
        _denoise_baseline(res_nlm.degraded_image, method="nlm", strength=10.0)
        nlm_ms = round((time.perf_counter() - t_n) * 1000.0, 2)

        t_d = time.perf_counter()
        _denoise_dncnn(res_nlm.degraded_image)
        deep_ms = round((time.perf_counter() - t_d) * 1000.0, 2)

        deg_m = res_nlm.metrics["degraded"]
        bilat_m = res_bilat.metrics["baseline"]
        nlm_m = res_nlm.metrics["baseline"]
        deep_m = res_nlm.metrics["deep"]

        restored_img = res_nlm.deep_image.copy()

        # --- Step 3: Depth Estimation & Bokeh ---
        t3a = time.perf_counter()
        depth_map = estimate_depth(restored_img)
        depth_estimate_ms = round((time.perf_counter() - t3a) * 1000.0, 2)

        t3b = time.perf_counter()
        effect = apply_depth_effect(restored_img, depth_map, **DEPTH_PARAMS)
        depth_effect_ms = round((time.perf_counter() - t3b) * 1000.0, 2)
        step3_total_ms = round(depth_estimate_ms + depth_effect_ms, 2)

        # --- Step 4: SigLIP encode timing ---
        t4a = time.perf_counter()
        img_vec = embedder.encode_image(restored_img)
        siglip_encode_image_ms = round((time.perf_counter() - t4a) * 1000.0, 2)

        t4b = time.perf_counter()
        _ = embedder.encode_image(effect.effect_image)
        siglip_encode_depth_ms = round((time.perf_counter() - t4b) * 1000.0, 2)

        sample_query = sample["suggested_queries"][0]
        t4c = time.perf_counter()
        _ = embedder.encode_text(sample_query)
        siglip_encode_text_ms = round((time.perf_counter() - t4c) * 1000.0, 2)

        stats = alignment.stats
        scene_report = {
            "scene_id": sid,
            "title": sample["title"],
            "category": sample["category"],
            "num_views": len(views),
            "source_credit": sample.get("source_credit", ""),
            "image_size": [int(restored_img.shape[1]), int(restored_img.shape[0])],
            "step1_alignment": {
                "status": alignment.status,
                "reason": alignment.reason,
                "reference_index": alignment.reference_index,
                "detector": stats.get("detector", "SIFT"),
                "keypoints_per_image": stats.get("keypoints_per_image", []),
                "raw_matches": int(stats.get("raw_matches", 0)),
                "filtered_matches": int(stats.get("filtered_matches", 0)),
                "inliers": int(stats.get("inliers", 0)),
                "inlier_ratio": float(stats.get("inlier_ratio", 0.0)),
                "overlap_ratio": float(stats.get("overlap_ratio", 0.0)),
                "pairs": stats.get("pairs", []),
                "runtime_ms": step1_ms,
            },
            "step2_restoration": {
                "baseline_strength": 10.0,
                "roi": list(res_nlm.roi),
                "gt_alignment_note": res_nlm.gt_alignment_note,
                "versions": {
                    "degraded": {"psnr": deg_m["psnr"], "ssim": deg_m["ssim"]},
                    "bilateral": {"psnr": bilat_m["psnr"], "ssim": bilat_m["ssim"], "runtime_ms": bilateral_ms},
                    "nlm": {"psnr": nlm_m["psnr"], "ssim": nlm_m["ssim"], "runtime_ms": nlm_ms},
                    "deep": {"psnr": deep_m["psnr"], "ssim": deep_m["ssim"], "runtime_ms": deep_ms},
                },
                "improvements": {
                    "deep_vs_degraded": {
                        "psnr_db": round(deep_m["psnr"] - deg_m["psnr"], 2),
                        "ssim": round(deep_m["ssim"] - deg_m["ssim"], 4),
                    },
                    "deep_vs_nlm": {
                        "psnr_db": round(deep_m["psnr"] - nlm_m["psnr"], 2),
                        "ssim": round(deep_m["ssim"] - nlm_m["ssim"], 4),
                    },
                    "deep_vs_bilateral": {
                        "psnr_db": round(deep_m["psnr"] - bilat_m["psnr"], 2),
                        "ssim": round(deep_m["ssim"] - bilat_m["ssim"], 4),
                    },
                },
                "restore_image_call_ms": {
                    "nlm_call_ms": nlm_call_ms,
                    "bilateral_call_ms": bilat_call_ms,
                },
            },
            "step3_depth": {
                "source": "deep",
                "params": dict(DEPTH_PARAMS),
                "depth_estimate_ms": depth_estimate_ms,
                "depth_effect_ms": depth_effect_ms,
                "total_ms": step3_total_ms,
            },
            "step4_semantic_encode": {
                "model_id": SIGLIP_MODEL_ID,
                "embedding_dim": int(img_vec.shape[0]),
                "siglip_encode_image_ms": siglip_encode_image_ms,
                "siglip_encode_depth_effect_ms": siglip_encode_depth_ms,
                "siglip_encode_text_ms": siglip_encode_text_ms,
            },
            "total_pipeline_ms": round(step1_ms + deep_ms + step3_total_ms + siglip_encode_image_ms, 2),
        }
        scene_reports.append(scene_report)
        scene_artifacts[sid] = {
            "scene_id": sid,
            "title": sample["title"],
            "group": "main_sample",
            "source_credit": sample.get("source_credit", ""),
            "native_channels": 3,
            "converted_from_grayscale": False,
            "image_size": [int(restored_img.shape[1]), int(restored_img.shape[0])],
            "restoration_source": "deep",
            "restoration_metrics": res_nlm.metrics,
            "suggested_queries": list(sample.get("suggested_queries", [])),
            "restored_img": restored_img,
            "depth_effect_img": effect.effect_image.copy(),
        }

    # Also verify the built-in rejection gate on error_different_scenes (read-only)
    rejection_check: dict[str, Any] | None = None
    if "error_different_scenes" in samples_by_id:
        err_sample = samples_by_id["error_different_scenes"]
        err_views = [load_rgb_image(SAMPLES_DIR / rel) for rel in err_sample["views"]]
        t_err = time.perf_counter()
        err_align = align_and_stitch(err_views, detector="sift")
        err_ms = round((time.perf_counter() - t_err) * 1000.0, 2)
        rejection_check = {
            "scene_id": "error_different_scenes",
            "status": err_align.status,
            "reason": err_align.reason,
            "raw_matches": int(err_align.stats.get("raw_matches", 0)),
            "filtered_matches": int(err_align.stats.get("filtered_matches", 0)),
            "inliers": int(err_align.stats.get("inliers", 0)),
            "inlier_ratio": float(err_align.stats.get("inlier_ratio", 0.0)),
            "overlap_ratio": float(err_align.stats.get("overlap_ratio", 0.0)),
            "runtime_ms": err_ms,
        }

    def _avg(values: list[float], digits: int) -> float:
        return round(float(sum(values) / max(1, len(values))), digits)

    averages = {
        "degraded": {
            "mean_psnr": _avg([s["step2_restoration"]["versions"]["degraded"]["psnr"] for s in scene_reports], 2),
            "mean_ssim": _avg([s["step2_restoration"]["versions"]["degraded"]["ssim"] for s in scene_reports], 4),
        },
        "bilateral": {
            "mean_psnr": _avg([s["step2_restoration"]["versions"]["bilateral"]["psnr"] for s in scene_reports], 2),
            "mean_ssim": _avg([s["step2_restoration"]["versions"]["bilateral"]["ssim"] for s in scene_reports], 4),
            "mean_runtime_ms": _avg([s["step2_restoration"]["versions"]["bilateral"]["runtime_ms"] for s in scene_reports], 2),
        },
        "nlm": {
            "mean_psnr": _avg([s["step2_restoration"]["versions"]["nlm"]["psnr"] for s in scene_reports], 2),
            "mean_ssim": _avg([s["step2_restoration"]["versions"]["nlm"]["ssim"] for s in scene_reports], 4),
            "mean_runtime_ms": _avg([s["step2_restoration"]["versions"]["nlm"]["runtime_ms"] for s in scene_reports], 2),
        },
        "deep": {
            "mean_psnr": _avg([s["step2_restoration"]["versions"]["deep"]["psnr"] for s in scene_reports], 2),
            "mean_ssim": _avg([s["step2_restoration"]["versions"]["deep"]["ssim"] for s in scene_reports], 4),
            "mean_runtime_ms": _avg([s["step2_restoration"]["versions"]["deep"]["runtime_ms"] for s in scene_reports], 2),
        },
        "mean_improvements": {
            "deep_vs_degraded": {
                "psnr_db": _avg([s["step2_restoration"]["improvements"]["deep_vs_degraded"]["psnr_db"] for s in scene_reports], 2),
                "ssim": _avg([s["step2_restoration"]["improvements"]["deep_vs_degraded"]["ssim"] for s in scene_reports], 4),
            },
            "deep_vs_nlm": {
                "psnr_db": _avg([s["step2_restoration"]["improvements"]["deep_vs_nlm"]["psnr_db"] for s in scene_reports], 2),
                "ssim": _avg([s["step2_restoration"]["improvements"]["deep_vs_nlm"]["ssim"] for s in scene_reports], 4),
            },
            "deep_vs_bilateral": {
                "psnr_db": _avg([s["step2_restoration"]["improvements"]["deep_vs_bilateral"]["psnr_db"] for s in scene_reports], 2),
                "ssim": _avg([s["step2_restoration"]["improvements"]["deep_vs_bilateral"]["ssim"] for s in scene_reports], 4),
            },
        },
        "mean_runtimes_ms": {
            "step1_alignment": _avg([s["step1_alignment"]["runtime_ms"] for s in scene_reports], 2),
            "step2_bilateral": _avg([s["step2_restoration"]["versions"]["bilateral"]["runtime_ms"] for s in scene_reports], 2),
            "step2_nlm": _avg([s["step2_restoration"]["versions"]["nlm"]["runtime_ms"] for s in scene_reports], 2),
            "step2_deep": _avg([s["step2_restoration"]["versions"]["deep"]["runtime_ms"] for s in scene_reports], 2),
            "step3_depth_estimate": _avg([s["step3_depth"]["depth_estimate_ms"] for s in scene_reports], 2),
            "step3_depth_effect": _avg([s["step3_depth"]["depth_effect_ms"] for s in scene_reports], 2),
            "step3_total": _avg([s["step3_depth"]["total_ms"] for s in scene_reports], 2),
            "step4_encode_image": _avg([s["step4_semantic_encode"]["siglip_encode_image_ms"] for s in scene_reports], 2),
            "step4_encode_text": _avg([s["step4_semantic_encode"]["siglip_encode_text_ms"] for s in scene_reports], 2),
            "total_pipeline_ms": _avg([s["total_pipeline_ms"] for s in scene_reports], 2),
        },
    }

    experiments_summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": get_device_info(),
        "models": {
            "restoration_baseline_bilateral": "OpenCV Bilateral Filter (d=9, strength=10)",
            "restoration_baseline_nlm": "OpenCV Non-Local Means (h=10, hColor=10)",
            "restoration_deep": "DnCNN Color Blind (20 layers, cszn/KAIR)",
            "depth": DEPTH_MODEL_ID,
            "semantic": SIGLIP_MODEL_ID,
        },
        "model_load_ms": model_load_ms,
        "scene_count": len(scene_reports),
        "scenes": scene_reports,
        "averages": averages,
        "rejection_gate_check": rejection_check,
    }
    return experiments_summary, scene_artifacts


def _evaluate_query_set(
    archive: SemanticArchive,
    queries: list[dict[str, Any]],
    scene_to_item_id: dict[str, str],
) -> list[dict[str, Any]]:
    top_k = max(1, archive.count())
    results: list[dict[str, Any]] = []
    for q in queries:
        t0 = time.perf_counter()
        hits = archive.search(q["query"], top_k=top_k)
        query_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rankings = [
            {
                "rank": idx,
                "item_id": h.item.item_id,
                "scene_id": str(h.item.metadata.get("scene_id", "")),
                "title": h.item.title,
                "cosine_similarity": h.cosine_similarity,
                "match_score": h.match_score,
            }
            for idx, h in enumerate(hits, start=1)
        ]

        top1 = rankings[0]
        exp_sid = q["expected_scene_id"]
        exp_iid = scene_to_item_id.get(exp_sid) if exp_sid is not None else None

        if exp_sid is not None:
            exp_entry = next(r for r in rankings if r["scene_id"] == exp_sid)
            neg_entries = [r for r in rankings if r["scene_id"] != exp_sid]
            hardest_neg = neg_entries[0]
            mean_neg = round(float(sum(r["cosine_similarity"] for r in neg_entries) / len(neg_entries)), 4)
            margin_hardest = round(exp_entry["cosine_similarity"] - hardest_neg["cosine_similarity"], 4)
            hit_top1: bool | None = exp_entry["rank"] == 1
            hit_top3: bool | None = exp_entry["rank"] <= 3
            expected_rank: int | None = exp_entry["rank"]
            expected_cosine: float | None = exp_entry["cosine_similarity"]
            hardest_neg_scene = hardest_neg["scene_id"]
            hardest_neg_cos = hardest_neg["cosine_similarity"]
        else:
            expected_rank = None
            expected_cosine = None
            hit_top1 = None
            hit_top3 = None
            hardest_neg_scene = top1["scene_id"]
            hardest_neg_cos = top1["cosine_similarity"]
            mean_neg = round(float(sum(r["cosine_similarity"] for r in rankings) / len(rankings)), 4)
            margin_hardest = None

        results.append(
            {
                "query_id": q["query_id"],
                "group": q["group"],
                "language": q["language"],
                "query": q["query"],
                "expected_scene_id": exp_sid,
                "expected_item_id": exp_iid,
                "top1_scene_id": top1["scene_id"],
                "top1_item_id": top1["item_id"],
                "top1_cosine": top1["cosine_similarity"],
                "top1_match_score": top1["match_score"],
                "expected_rank": expected_rank,
                "expected_cosine": expected_cosine,
                "hardest_negative_scene_id": hardest_neg_scene,
                "hardest_negative_cosine": hardest_neg_cos,
                "mean_negative_cosine": mean_neg,
                "margin_vs_hardest_negative": margin_hardest,
                "hit_top1": hit_top1,
                "hit_top3": hit_top3,
                "query_ms": query_ms,
                "rankings": rankings,
            }
        )
    return results


def _run_part_b_semantic(
    main_artifacts: dict[str, dict[str, Any]],
    embedder: SiglipEmbedder,
) -> dict[str, Any]:
    """Run 8-scene semantic evaluation, 16 queries, restored vs depth_effect ablation, and cold rebuild check."""
    rng = np.random.default_rng(204)
    extended_items = _build_extended_offline_scenes(rng)

    gallery_items: list[dict[str, Any]] = [main_artifacts[sid] for sid in MAIN_SAMPLE_IDS] + extended_items

    # 16 benchmark queries: 8 Group 1 (4 vi/en pairs) + 4 Group 2 (4 extended vi+en) + 4 Group 3 (OOD vi+en)
    queries: list[dict[str, Any]] = [
        # Group 1: 4 Vietnamese/English equivalent pairs for the 4 main sample scenes
        {
            "query_id": "q01_astro_vi",
            "group": "multilingual_pair",
            "language": "vi",
            "query": "nữ phi hành gia mặc đồ bảo hộ màu cam",
            "expected_scene_id": "astronaut_3view",
        },
        {
            "query_id": "q02_astro_en",
            "group": "multilingual_pair",
            "language": "en",
            "query": "portrait of an astronaut in an orange spacesuit",
            "expected_scene_id": "astronaut_3view",
        },
        {
            "query_id": "q03_coffee_vi",
            "group": "multilingual_pair",
            "language": "vi",
            "query": "tách cà phê espresso đặt trên đĩa",
            "expected_scene_id": "coffee_2view",
        },
        {
            "query_id": "q04_coffee_en",
            "group": "multilingual_pair",
            "language": "en",
            "query": "a cup of coffee on a saucer",
            "expected_scene_id": "coffee_2view",
        },
        {
            "query_id": "q05_rocket_vi",
            "group": "multilingual_pair",
            "language": "vi",
            "query": "tên lửa trên bệ phóng vào ban đêm",
            "expected_scene_id": "rocket_single",
        },
        {
            "query_id": "q06_rocket_en",
            "group": "multilingual_pair",
            "language": "en",
            "query": "a rocket standing on a launchpad at night",
            "expected_scene_id": "rocket_single",
        },
        {
            "query_id": "q07_cat_vi",
            "group": "multilingual_pair",
            "language": "vi",
            "query": "chú mèo lông màu cam nhìn gần",
            "expected_scene_id": "cat_single",
        },
        {
            "query_id": "q08_cat_en",
            "group": "multilingual_pair",
            "language": "en",
            "query": "close-up portrait of an orange cat",
            "expected_scene_id": "cat_single",
        },
        # Group 2: 4 queries covering all 4 extended scenes (color / object / context, vi + en)
        {
            "query_id": "q09_hubble_vi",
            "group": "extended_in_domain",
            "language": "vi",
            "query": "bầu trời vũ trụ với nhiều thiên hà và ngôi sao sáng",
            "expected_scene_id": "ext_hubble_deep_field",
        },
        {
            "query_id": "q10_retina_en",
            "group": "extended_in_domain",
            "language": "en",
            "query": "orange medical retina eye scan showing blood vessels",
            "expected_scene_id": "ext_retina",
        },
        {
            "query_id": "q11_camera_vi",
            "group": "extended_in_domain",
            "language": "vi",
            "query": "người đàn ông đứng cầm máy ảnh chụp hình ngoài trời",
            "expected_scene_id": "ext_camera",
        },
        {
            "query_id": "q12_coins_en",
            "group": "extended_in_domain",
            "language": "en",
            "query": "ancient round metal coins arranged on a flat surface",
            "expected_scene_id": "ext_coins",
        },
        # Group 3: 4 out-of-domain negative queries (2 vi + 2 en)
        {
            "query_id": "q13_ood_car_vi",
            "group": "out_of_domain",
            "language": "vi",
            "query": "chiếc ô tô màu đỏ chạy trên đường phố",
            "expected_scene_id": None,
        },
        {
            "query_id": "q14_ood_beach_vi",
            "group": "out_of_domain",
            "language": "vi",
            "query": "bãi biển cát trắng lúc hoàng hôn",
            "expected_scene_id": None,
        },
        {
            "query_id": "q15_ood_car_en",
            "group": "out_of_domain",
            "language": "en",
            "query": "a red sports car on a highway",
            "expected_scene_id": None,
        },
        {
            "query_id": "q16_ood_beach_en",
            "group": "out_of_domain",
            "language": "en",
            "query": "tropical beach sunset with palm trees",
            "expected_scene_id": None,
        },
    ]

    with tempfile.TemporaryDirectory(prefix="studio_semantic_eval_") as tmp_str:
        tmp_root = Path(tmp_str)

        # 1. Build isolated 8-scene archive (indexed from DnCNN restored images)
        archive_8 = SemanticArchive(tmp_root / "archive_8", embedder=embedder)
        scene_to_item_id: dict[str, str] = {}
        gallery_metadata: list[dict[str, Any]] = []
        for entry in gallery_items:
            sid = entry["scene_id"]
            item_id = f"eval_{sid}"
            scene_to_item_id[sid] = item_id
            archive_8.add_item(
                restored_img=entry["restored_img"],
                depth_effect_img=entry["depth_effect_img"],
                title=entry["title"],
                metadata={
                    "scene_id": sid,
                    "group": entry["group"],
                    "source_credit": entry["source_credit"],
                    "restoration_source": "deep",
                },
                index_source="restored",
                item_id=item_id,
            )
            gallery_metadata.append(
                {
                    "scene_id": sid,
                    "item_id": item_id,
                    "title": entry["title"],
                    "group": entry["group"],
                    "source_credit": entry["source_credit"],
                    "native_channels": entry["native_channels"],
                    "converted_from_grayscale": entry["converted_from_grayscale"],
                    "image_size": entry["image_size"],
                    "noise_sigma": entry.get("noise_sigma"),
                    "restoration_source": "deep",
                    "restoration_metrics": entry.get("restoration_metrics"),
                }
            )

        query_results = _evaluate_query_set(archive_8, queries, scene_to_item_id)

        # 2. Cold-restart export -> import -> unlink index.npz -> rebuild_index -> verify rankings & cosine
        zip_path = archive_8.export_zip(tmp_root / "eval_collection_8.zip")
        cold_dir = tmp_root / "cold_restart_8"
        imported = SemanticArchive(cold_dir, embedder=embedder)
        imported_count = imported.import_zip(zip_path, rebuild=True)
        if imported.index_path.exists():
            imported.index_path.unlink()

        cold_archive = SemanticArchive(cold_dir, embedder=embedder)
        rebuilt_count = cold_archive.rebuild_index()
        rebuilt_results = _evaluate_query_set(cold_archive, queries, scene_to_item_id)

        rankings_identical = True
        max_abs_cos_diff = 0.0
        for before, after in zip(query_results, rebuilt_results):
            before_ids = [r["item_id"] for r in before["rankings"]]
            after_ids = [r["item_id"] for r in after["rankings"]]
            if before_ids != after_ids:
                rankings_identical = False
            for rb, ra in zip(before["rankings"], after["rankings"]):
                diff = abs(rb["cosine_similarity"] - ra["cosine_similarity"])
                if diff > max_abs_cos_diff:
                    max_abs_cos_diff = diff

        cold_restart_check = {
            "item_count": archive_8.count(),
            "imported_count": imported_count,
            "rebuilt_count": rebuilt_count,
            "queries_checked": len(queries),
            "rankings_identical": rankings_identical,
            "max_abs_cosine_diff": round(float(max_abs_cos_diff), 6),
            "tolerance": 1e-4,
            "passed": bool(
                imported_count == 8
                and rebuilt_count == 8
                and rankings_identical
                and max_abs_cos_diff <= 1e-4
            ),
        }

        # 3. Ablation on 4-scene main sample archive: index_source="restored" vs "depth_effect"
        group1_queries = [q for q in queries if q["group"] == "multilingual_pair"]
        ablation_4: dict[str, Any] = {}
        for index_src in ("restored", "depth_effect"):
            arch_4 = SemanticArchive(tmp_root / f"archive_4_{index_src}", embedder=embedder)
            map_4: dict[str, str] = {}
            for sid in MAIN_SAMPLE_IDS:
                art = main_artifacts[sid]
                iid = f"s4_{sid}"
                map_4[sid] = iid
                arch_4.add_item(
                    restored_img=art["restored_img"],
                    depth_effect_img=art["depth_effect_img"],
                    title=art["title"],
                    metadata={"scene_id": sid, "index_source": index_src},
                    index_source=index_src,
                    item_id=iid,
                )
            qres_4 = _evaluate_query_set(arch_4, group1_queries, map_4)
            t1_hits = sum(1 for r in qres_4 if r["hit_top1"])
            mean_pos = round(float(sum(r["expected_cosine"] for r in qres_4) / len(qres_4)), 4)
            mean_hard_neg = round(float(sum(r["hardest_negative_cosine"] for r in qres_4) / len(qres_4)), 4)
            ablation_4[index_src] = {
                "gallery_size": 4,
                "queries_count": len(qres_4),
                "top1_hits": t1_hits,
                "top1_accuracy": round(t1_hits / len(qres_4), 4),
                "mean_positive_cosine": mean_pos,
                "mean_hardest_negative_cosine": mean_hard_neg,
                "mean_margin_vs_hardest_negative": round(mean_pos - mean_hard_neg, 4),
                "per_query": [
                    {
                        "query_id": r["query_id"],
                        "language": r["language"],
                        "expected_scene_id": r["expected_scene_id"],
                        "top1_scene_id": r["top1_scene_id"],
                        "hit_top1": r["hit_top1"],
                        "expected_cosine": r["expected_cosine"],
                        "hardest_negative_cosine": r["hardest_negative_cosine"],
                        "margin_vs_hardest_negative": r["margin_vs_hardest_negative"],
                    }
                    for r in qres_4
                ],
            }

        ablation_4["delta_depth_minus_restored"] = {
            "top1_accuracy_delta": round(
                ablation_4["depth_effect"]["top1_accuracy"] - ablation_4["restored"]["top1_accuracy"], 4
            ),
            "mean_positive_cosine_delta": round(
                ablation_4["depth_effect"]["mean_positive_cosine"] - ablation_4["restored"]["mean_positive_cosine"], 4
            ),
            "mean_margin_delta": round(
                ablation_4["depth_effect"]["mean_margin_vs_hardest_negative"]
                - ablation_4["restored"]["mean_margin_vs_hardest_negative"],
                4,
            ),
        }

    # 4. Aggregate metrics over the 16 queries
    in_domain = [r for r in query_results if r["group"] != "out_of_domain"]
    group1 = [r for r in query_results if r["group"] == "multilingual_pair"]
    group2 = [r for r in query_results if r["group"] == "extended_in_domain"]
    ood = [r for r in query_results if r["group"] == "out_of_domain"]

    top1_hits = sum(1 for r in in_domain if r["hit_top1"])
    top3_hits = sum(1 for r in in_domain if r["hit_top3"])
    g1_top1_hits = sum(1 for r in group1 if r["hit_top1"])
    g2_top1_hits = sum(1 for r in group2 if r["hit_top1"])

    pos_cosines = [float(r["expected_cosine"]) for r in in_domain]
    hardest_neg_cosines = [float(r["hardest_negative_cosine"]) for r in in_domain]
    all_neg_cosines = [
        float(rank_item["cosine_similarity"])
        for r in in_domain
        for rank_item in r["rankings"]
        if rank_item["scene_id"] != r["expected_scene_id"]
    ]
    ood_top1_cosines = [float(r["top1_cosine"]) for r in ood]
    ood_all_cosines = [float(rank_item["cosine_similarity"]) for r in ood for rank_item in r["rankings"]]

    mean_pos = round(float(sum(pos_cosines) / len(pos_cosines)), 4)
    mean_neg = round(float(sum(all_neg_cosines) / len(all_neg_cosines)), 4)
    mean_hardest_neg = round(float(sum(hardest_neg_cosines) / len(hardest_neg_cosines)), 4)
    mean_ood_top1 = round(float(sum(ood_top1_cosines) / len(ood_top1_cosines)), 4)
    max_ood = round(float(max(ood_top1_cosines)), 4)
    mean_ood_all = round(float(sum(ood_all_cosines) / len(ood_all_cosines)), 4)

    # Language breakdown on in-domain queries
    per_language: dict[str, Any] = {}
    for lang in ("vi", "en"):
        subset = [r for r in in_domain if r["language"] == lang]
        hits_l = sum(1 for r in subset if r["hit_top1"])
        hits3_l = sum(1 for r in subset if r["hit_top3"])
        per_language[lang] = {
            "count": len(subset),
            "top1_hits": hits_l,
            "top1_accuracy": round(hits_l / len(subset), 4),
            "top3_hits": hits3_l,
            "top3_accuracy": round(hits3_l / len(subset), 4),
            "mean_positive_cosine": round(float(sum(r["expected_cosine"] for r in subset) / len(subset)), 4),
        }

    # Multilingual equivalence across the 4 Group 1 pairs
    multilingual_pairs: list[dict[str, Any]] = []
    for sid in MAIN_SAMPLE_IDS:
        vi_res = next(r for r in group1 if r["expected_scene_id"] == sid and r["language"] == "vi")
        en_res = next(r for r in group1 if r["expected_scene_id"] == sid and r["language"] == "en")
        abs_diff = round(abs(vi_res["expected_cosine"] - en_res["expected_cosine"]), 4)
        multilingual_pairs.append(
            {
                "scene_id": sid,
                "query_vi": vi_res["query"],
                "query_en": en_res["query"],
                "vi_top1_scene_id": vi_res["top1_scene_id"],
                "en_top1_scene_id": en_res["top1_scene_id"],
                "same_top1": vi_res["top1_scene_id"] == en_res["top1_scene_id"],
                "both_correct_top1": bool(vi_res["hit_top1"] and en_res["hit_top1"]),
                "vi_target_cosine": vi_res["expected_cosine"],
                "en_target_cosine": en_res["expected_cosine"],
                "abs_cosine_diff": abs_diff,
                "signed_diff_vi_minus_en": round(vi_res["expected_cosine"] - en_res["expected_cosine"], 4),
            }
        )

    failure_cases = [
        {
            "query_id": r["query_id"],
            "group": r["group"],
            "language": r["language"],
            "query": r["query"],
            "expected_scene_id": r["expected_scene_id"],
            "predicted_top1_scene_id": r["top1_scene_id"],
            "expected_rank": r["expected_rank"],
            "expected_cosine": r["expected_cosine"],
            "predicted_top1_cosine": r["top1_cosine"],
            "cosine_gap_to_top1": round(r["top1_cosine"] - float(r["expected_cosine"]), 4),
        }
        for r in in_domain
        if not r["hit_top1"]
    ]

    ood_false_positives = [
        {
            "query_id": r["query_id"],
            "language": r["language"],
            "query": r["query"],
            "false_positive_top1_scene_id": r["top1_scene_id"],
            "false_positive_top1_cosine": r["top1_cosine"],
            "false_positive_top1_match_score": r["top1_match_score"],
            "mean_cosine_across_gallery": r["mean_negative_cosine"],
        }
        for r in ood
    ]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": get_device_info(),
        "model_id": SIGLIP_MODEL_ID,
        "gallery_size": len(gallery_metadata),
        "gallery": gallery_metadata,
        "summary_metrics": {
            "in_domain_query_count": len(in_domain),
            "out_of_domain_query_count": len(ood),
            "top1_hits": top1_hits,
            "top1_accuracy": round(top1_hits / len(in_domain), 4),
            "top3_hits": top3_hits,
            "top3_accuracy": round(top3_hits / len(in_domain), 4),
            "group1_multilingual_top1_hits": g1_top1_hits,
            "group1_multilingual_top1_accuracy": round(g1_top1_hits / len(group1), 4),
            "group2_extended_top1_hits": g2_top1_hits,
            "group2_extended_top1_accuracy": round(g2_top1_hits / len(group2), 4),
            "mean_positive_cosine": mean_pos,
            "mean_negative_cosine": mean_neg,
            "mean_hardest_negative_cosine": mean_hardest_neg,
            "mean_ood_top1_cosine": mean_ood_top1,
            "max_ood_cosine": max_ood,
            "mean_ood_all_cosine": mean_ood_all,
            "separation_margins": {
                "positive_minus_mean_negative": round(mean_pos - mean_neg, 4),
                "positive_minus_hardest_negative": round(mean_pos - mean_hardest_neg, 4),
                "positive_minus_ood_top1": round(mean_pos - mean_ood_top1, 4),
                "positive_minus_ood_mean": round(mean_pos - mean_ood_all, 4),
            },
            "per_language_in_domain": per_language,
        },
        "multilingual_equivalence": {
            "pairs": multilingual_pairs,
            "pairs_matching_top1": sum(1 for p in multilingual_pairs if p["same_top1"]),
            "all_pairs_same_top1": all(p["same_top1"] for p in multilingual_pairs),
            "mean_abs_cosine_diff": round(
                float(sum(p["abs_cosine_diff"] for p in multilingual_pairs) / len(multilingual_pairs)), 4
            ),
        },
        "index_source_ablation_4scenes": ablation_4,
        "cold_restart_rebuild_check": cold_restart_check,
        "failure_cases": failure_cases,
        "ood_false_positive_analysis": {
            "queries": ood_false_positives,
            "note": (
                "Kho tìm kiếm hiện xếp hạng toàn bộ ảnh theo cosine similarity và luôn trả về Top-1 ngay cả với truy vấn ngoài miền. "
                "Cần so sánh biên độ positive_minus_ood_top1 để thiết lập ngưỡng từ chối (confidence threshold) cho phiên bản sản phẩm."
            ),
        },
        "queries": query_results,
    }


def run_all_experiments(output_dir: Path = DEFAULT_OUTPUT_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    samples_by_id = _load_manifest_samples()
    embedder = SiglipEmbedder()
    model_load_ms = _warmup_models(embedder)

    experiments_summary, main_artifacts = _run_part_a_samples(samples_by_id, embedder, model_load_ms)
    semantic_eval = _run_part_b_semantic(main_artifacts, embedder)

    _write_json(output_dir / "experiments_summary.json", experiments_summary)
    _write_json(output_dir / "semantic_eval.json", semantic_eval)
    return experiments_summary, semantic_eval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    exp_summary, sem_eval = run_all_experiments(args.output_dir)

    print(f"[OK] Saved {args.output_dir / 'experiments_summary.json'}")
    for s in exp_summary["scenes"]:
        v = s["step2_restoration"]["versions"]
        print(
            f"  - {s['scene_id']}: deg={v['degraded']['psnr']:.2f}/{v['degraded']['ssim']:.4f}, "
            f"bilat={v['bilateral']['psnr']:.2f}/{v['bilateral']['ssim']:.4f}, "
            f"nlm={v['nlm']['psnr']:.2f}/{v['nlm']['ssim']:.4f}, "
            f"deep={v['deep']['psnr']:.2f}/{v['deep']['ssim']:.4f}"
        )

    sm = sem_eval["summary_metrics"]
    cold = sem_eval["cold_restart_rebuild_check"]
    print(f"[OK] Saved {args.output_dir / 'semantic_eval.json'}")
    print(
        f"  - 8-scene Semantic Search: Top-1={sm['top1_hits']}/{sm['in_domain_query_count']} ({sm['top1_accuracy']*100:.1f}%), "
        f"Top-3={sm['top3_hits']}/{sm['in_domain_query_count']} ({sm['top3_accuracy']*100:.1f}%), "
        f"pos={sm['mean_positive_cosine']:.4f}, neg={sm['mean_negative_cosine']:.4f}, "
        f"ood_top1={sm['mean_ood_top1_cosine']:.4f}, cold_rebuild_passed={cold['passed']} "
        f"(max_diff={cold['max_abs_cosine_diff']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
