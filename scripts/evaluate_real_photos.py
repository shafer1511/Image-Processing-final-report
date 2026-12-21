"""Drop-in 4-stage evaluation CLI for self-captured real photographs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any

from studio.alignment import align_and_stitch
from studio.config import (
    DEPTH_MODEL_ID,
    MAX_WORKING_DIM,
    get_device_info,
)
from studio.depth_effects import apply_depth_effect, estimate_depth
from studio.image_io import crop_roi, load_rgb_image, save_rgb_image
from studio.restoration import restore_image
from studio.semantic_archive import EmbedderProtocol, SemanticArchive, SiglipEmbedder

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "data" / "real_photos"
DEFAULT_OUTPUT_DIR = ROOT / "examples_output" / "real_photos"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class SceneSpec:
    scene_id: str
    title: str
    description: str
    views: list[Path]
    clean_gt: Path | None = None
    suggested_queries: list[str] = field(default_factory=list)
    expected_alignment: str | None = None
    source: str = "autoscan"


def _report_path(path: Path) -> str:
    """Keep project paths usable on a second machine."""
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else str(path)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _sanitize_id(raw: str, prefix: str = "real_") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip()).strip("_")
    if not cleaned:
        cleaned = "scene"
    candidate = f"{prefix}{cleaned}" if prefix else cleaned
    return candidate[:64]


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def discover_scenes(input_dir: Path) -> tuple[list[SceneSpec], list[dict[str, Any]]]:
    """Discover real-photo scenes from manifest.json or by auto-scanning 1..3-image subfolders."""
    scenes: list[SceneSpec] = []
    skipped: list[dict[str, Any]] = []

    if not input_dir.exists() or not input_dir.is_dir():
        return scenes, skipped

    manifest_path = input_dir / "manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = list(data.get("scenes") or data.get("samples") or [])
        for entry in entries:
            sid = str(entry.get("id", "")).strip() or "scene"
            raw_views = list(entry.get("views") or [])
            view_paths = [input_dir / rel for rel in raw_views]
            missing = [str(rel) for rel, p in zip(raw_views, view_paths) if not _is_image_file(p)]
            if not view_paths or len(view_paths) > 3:
                skipped.append(
                    {
                        "scene_id": sid,
                        "reason": f"Số lượng ảnh không hợp lệ ({len(view_paths)}; yêu cầu 1-3 ảnh).",
                    }
                )
                continue
            if missing:
                skipped.append(
                    {
                        "scene_id": sid,
                        "reason": f"Thiếu tệp ảnh khai báo trong manifest.json: {', '.join(missing)}",
                    }
                )
                continue

            gt_rel = entry.get("clean_gt")
            gt_path: Path | None = None
            if gt_rel:
                cand = input_dir / str(gt_rel)
                if _is_image_file(cand):
                    gt_path = cand

            scenes.append(
                SceneSpec(
                    scene_id=sid,
                    title=str(entry.get("title") or sid),
                    description=str(entry.get("description") or ""),
                    views=view_paths,
                    clean_gt=gt_path,
                    suggested_queries=[str(q).strip() for q in (entry.get("suggested_queries") or []) if str(q).strip()],
                    expected_alignment=entry.get("expected_alignment"),
                    source="manifest",
                )
            )
        return scenes, skipped

    for subdir in sorted(p for p in input_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        all_imgs = sorted(p for p in subdir.iterdir() if _is_image_file(p))
        gt_candidates = [p for p in all_imgs if p.stem.lower() == "clean_gt"]
        view_paths = [p for p in all_imgs if p.stem.lower() != "clean_gt"]

        if not view_paths:
            skipped.append({"scene_id": subdir.name, "reason": "Thư mục chưa có ảnh đầu vào (bỏ qua clean_gt.*)."})
            continue
        if len(view_paths) > 3:
            skipped.append(
                {
                    "scene_id": subdir.name,
                    "reason": f"Có {len(view_paths)} ảnh (vượt quá giới hạn 1-3 ảnh mỗi cảnh).",
                }
            )
            continue

        scenes.append(
            SceneSpec(
                scene_id=subdir.name,
                title=subdir.name,
                description="",
                views=view_paths,
                clean_gt=gt_candidates[0] if gt_candidates else None,
                suggested_queries=[],
                expected_alignment=None,
                source="autoscan",
            )
        )

    return scenes, skipped


def format_empty_instructions(input_dir: Path, skipped: list[dict[str, Any]]) -> str:
    lines = [
        f"[INFO] Chưa tìm thấy bộ ảnh thực tế hợp lệ nào trong: {input_dir}",
        "",
        "Hướng dẫn thả nhanh 7 ảnh tự chụp vào 4 thư mục con:",
        f"  1. {input_dir / 'desk_3view'}           -> 3 ảnh bàn học / lớp học chụp 3 góc chồng lấp (~50-70%)",
        f"  2. {input_dir / 'subject_depth_1view'}  -> 1 ảnh chủ thể gần nổi bật trước hậu cảnh",
        f"  3. {input_dir / 'outdoor_2view'}        -> 2 ảnh ngoài trời chụp 2 góc chồng lấp",
        f"  4. {input_dir / 'lowlight_noisy_1view'} -> 1 ảnh thiếu sáng có nhiễu cảm biến thật",
        "",
        "Tùy chọn:",
        "  - Đặt thêm clean_gt.png cùng thư mục cảnh nếu có ảnh gốc sạch để tính PSNR/SSIM.",
        "  - Hoặc sao chép data/real_photos/manifest.template.json -> data/real_photos/manifest.json để gắn câu truy vấn.",
        "  - Xem chi tiết tại: data/real_photos/README.md",
        "",
        "Sau khi thả ảnh, chạy lại lệnh:",
        "  python -m scripts.evaluate_real_photos",
    ]
    if skipped:
        lines.append("")
        lines.append("Các mục bị bỏ qua khi quét:")
        for item in skipped:
            lines.append(f"  - {item['scene_id']}: {item['reason']}")
    return "\n".join(lines)


def _format_metric_cell(metrics: dict[str, Any] | None, key: str) -> str:
    if not metrics or key not in metrics or metrics[key] is None:
        return "N/A"
    entry = metrics[key]
    return f"{entry['psnr']:.2f} dB / {entry['ssim']:.4f}"


def render_summary_markdown(summary: dict[str, Any]) -> str:
    cfg = summary["config"]
    lines = [
        "# Báo cáo Đánh giá Ảnh Thực tế (Real-Photo Pipeline)",
        "",
        f"- **Thời điểm chạy (UTC):** `{summary['generated_at']}`",
        f"- **Thư mục đầu vào:** `{cfg['input_dir']}`",
        f"- **Thư mục đầu ra:** `{cfg['output_dir']}`",
        f"- **Thiết bị:** `{summary['device']['name']}` (`{summary['device']['device']}`)",
        f"- **Tham số:** baseline=`{cfg['baseline']}` (strength={cfg['baseline_strength']}), "
        f"synthetic_sigma=`{cfg['synthetic_sigma']}`, blur_strength=`{cfg['blur_strength']}`, "
        f"allow_reference_fallback=`{cfg['allow_reference_fallback']}`",
        f"- **Tổng số cảnh xử lý:** {summary['counts']['total_scenes']} "
        f"(thành công vào kho: {summary['counts']['archived_scenes']}, "
        f"bị từ chối ở Bước 1: {summary['counts']['rejected_scenes']})",
        "",
        "## 1. Bước 1 — Căn chỉnh & Ghép ảnh",
        "",
        "| Cảnh | Số ảnh | Trạng thái | Fallback | Raw | Filtered | Inliers | Inlier Ratio | Overlap | Thời gian (ms) |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for scene in summary["scenes"]:
        s1 = scene["step1_alignment"]
        st = s1["stats"]
        if s1["status"] == "single_passthrough":
            lines.append(
                f"| `{scene['scene_id']}` | 1 | `single_passthrough` | Không | — | — | — | — | — | {s1['runtime_ms']:.2f} |"
            )
            continue
        lines.append(
            f"| `{scene['scene_id']}` | {scene['num_views']} | `{s1['status']}` | "
            f"{'Có' if s1['used_reference_fallback'] else 'Không'} | "
            f"{st.get('raw_matches', 0)} | {st.get('filtered_matches', 0)} | "
            f"{st.get('inliers', 0)} | {st.get('inlier_ratio', 0.0):.4f} | "
            f"{st.get('overlap_ratio', 0.0):.4f} | {s1['runtime_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Bước 2 — Phục hồi ảnh (Degraded vs Bilateral vs NLM vs DnCNN)",
            "",
            "| Cảnh | Có GT / Synthetic | Degraded (PSNR / SSIM) | Bilateral (PSNR / SSIM) | NLM (PSNR / SSIM) | DnCNN (PSNR / SSIM) | Thời gian (ms) |",
            "| --- | --- | --- | --- | --- | --- | ---: |",
        ]
    )

    for scene in summary["scenes"]:
        s2 = scene["step2_restoration"]
        if s2 is None:
            lines.append(f"| `{scene['scene_id']}` | Không chạy (rejected) | N/A | N/A | N/A | N/A | 0.00 |")
            continue
        metrics = s2["metrics"]
        gt_flag = "Có" if metrics is not None else "Không (trực quan)"
        lines.append(
            f"| `{scene['scene_id']}` | {gt_flag} | "
            f"{_format_metric_cell(metrics, 'degraded')} | "
            f"{_format_metric_cell(metrics, 'bilateral')} | "
            f"{_format_metric_cell(metrics, 'nlm')} | "
            f"{_format_metric_cell(metrics, 'deep')} | "
            f"{s2['runtime_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Bước 3 — Ước lượng Độ sâu & Hiệu ứng Bokeh",
            "",
            "| Cảnh | Nguồn ảnh | Blur Strength | Diện tích mask ≥ 0,5 | Depth (ms) | Bokeh (ms) | Tổng Bước 3 (ms) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for scene in summary["scenes"]:
        s3 = scene["step3_depth"]
        if s3 is None:
            lines.append(f"| `{scene['scene_id']}` | Không chạy | - | - | 0.00 | 0.00 | 0.00 |")
            continue
        lines.append(
            f"| `{scene['scene_id']}` | `{s3['source']}` | {s3['params']['blur_strength']:.1f} | {s3['focus_fraction']:.1%} | "
            f"{s3['depth_estimate_ms']:.2f} | {s3['depth_effect_ms']:.2f} | {s3['total_ms']:.2f} |"
        )

    s4 = summary["step4_archive"]
    lines.extend(
        [
            "",
            "## 4. Bước 4 — Lưu trữ & Tìm kiếm Ngữ nghĩa",
            "",
            f"- **Mô hình embedding:** `{s4['model_id']}`",
            f"- **Số mục trong kho:** {s4['item_count']}",
            f"- **Gói xuất di động:** `{s4['collection_zip'] or 'Không tạo (kho rỗng)'}`",
        ]
    )

    queries = s4.get("queries") or []
    if queries:
        lines.append(f"**Đúng hạng 1** · {s4['queries_top1_hits']}/{s4['queries_run']} truy vấn.")
        lines.extend(
            [
                "",
                "| Truy vấn | Cảnh kỳ vọng | Top-1 trả về | Cosine | Match Score | Đúng Top-1 |",
                "| --- | --- | --- | ---: | ---: | --- |",
            ]
        )
        for q in queries:
            lines.append(
                f"| {q['query']} | `{q['expected_scene_id']}` | `{q['top1_scene_id']}` | "
                f"{q['top1_cosine']:.4f} | {q['top1_match_score']:.1f} | "
                f"{'Đúng' if q['hit_top1'] else 'Sai'} |"
            )

    lines.append("")
    return "\n".join(lines)


def evaluate_real_photos(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    synthetic_sigma: float = 0.0,
    baseline: str = "nlm",
    baseline_strength: float = 10.0,
    blur_strength: float = 16.0,
    detector: str = "sift",
    allow_reference_fallback: bool = False,
    embedder: EmbedderProtocol | None = None,
) -> dict[str, Any] | None:
    """Run the 4-stage pipeline on discovered real-photo scenes into an isolated output directory."""
    primary_baseline = baseline.strip().lower()
    if primary_baseline not in ("nlm", "bilateral"):
        raise ValueError(f"Baseline không hợp lệ: '{baseline}'. Chọn 'nlm' hoặc 'bilateral'.")
    secondary_baseline = "bilateral" if primary_baseline == "nlm" else "nlm"

    scenes, skipped = discover_scenes(input_dir)
    if not scenes:
        print(format_empty_instructions(input_dir, skipped))
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = output_dir / "archive"
    if archive_dir.exists():
        shutil.rmtree(archive_dir)

    active_embedder: EmbedderProtocol = embedder if embedder is not None else SiglipEmbedder()
    archive = SemanticArchive(archive_dir, embedder=active_embedder)

    used_item_ids: set[str] = set()
    scene_reports: list[dict[str, Any]] = []
    archived_queries: list[tuple[str, str, str]] = []  # (scene_id, item_id, query)

    for scene in scenes:
        scene_out = output_dir / scene.scene_id
        scene_out.mkdir(parents=True, exist_ok=True)

        images = [load_rgb_image(p, max_dim=MAX_WORKING_DIM) for p in scene.views]
        clean_gt_img = (
            load_rgb_image(scene.clean_gt, max_dim=MAX_WORKING_DIM)
            if scene.clean_gt is not None
            else None
        )

        # --- Step 1: Multi-view alignment & stitching ---
        t1 = time.perf_counter()
        alignment = align_and_stitch(images, detector=detector)
        step1_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        for idx, img in enumerate(images, start=1):
            save_rgb_image(img, scene_out / f"step1_input_{idx}.png")
        save_rgb_image(alignment.reference_image, scene_out / "step1_reference.png")
        for vis_key, vis_img in alignment.visuals.items():
            save_rgb_image(vis_img, scene_out / f"step1_{vis_key}.png")
        if alignment.merged_image is not None:
            save_rgb_image(alignment.merged_image, scene_out / "step1_merged.png")

        used_fallback = False
        if alignment.status in ("accepted", "single_passthrough") and alignment.merged_image is not None:
            step2_input = alignment.merged_image
            valid_pixels = alignment.valid_pixels
        elif allow_reference_fallback:
            used_fallback = True
            step2_input = alignment.reference_image.copy()
            valid_pixels = None
        else:
            scene_reports.append(
                {
                    "scene_id": scene.scene_id,
                    "title": scene.title,
                    "source": scene.source,
                    "num_views": len(images),
                    "has_clean_gt": clean_gt_img is not None,
                    "output_dir": _report_path(scene_out),
                    "step1_alignment": {
                        "status": alignment.status,
                        "reason": alignment.reason,
                        "reference_index": alignment.reference_index,
                        "used_reference_fallback": False,
                        "stats": alignment.stats,
                        "runtime_ms": step1_ms,
                    },
                    "step2_restoration": None,
                    "step3_depth": None,
                    "archived_item_id": None,
                }
            )
            continue

        # --- Step 2: Restoration (NLM + Bilateral + DnCNN) ---
        t2 = time.perf_counter()
        res_primary = restore_image(
            step2_input,
            clean_gt=clean_gt_img,
            baseline_method=primary_baseline,
            baseline_strength=baseline_strength,
            synthetic_noise_sigma=synthetic_sigma,
            valid_pixels=valid_pixels,
        )
        res_secondary = restore_image(
            step2_input,
            clean_gt=clean_gt_img,
            baseline_method=secondary_baseline,
            baseline_strength=baseline_strength,
            synthetic_noise_sigma=synthetic_sigma,
            valid_pixels=valid_pixels,
        )
        step2_ms = round((time.perf_counter() - t2) * 1000.0, 2)

        # NEVER substitute clean_gt for the restored image.
        restored_img = res_primary.deep_image.copy()

        nlm_img = res_primary.baseline_image if primary_baseline == "nlm" else res_secondary.baseline_image
        bilateral_img = res_primary.baseline_image if primary_baseline == "bilateral" else res_secondary.baseline_image

        save_rgb_image(res_primary.degraded_image, scene_out / "step2_degraded.png")
        save_rgb_image(res_primary.baseline_image, scene_out / "step2_baseline.png")
        save_rgb_image(nlm_img, scene_out / "step2_baseline_nlm.png")
        save_rgb_image(bilateral_img, scene_out / "step2_baseline_bilateral.png")
        save_rgb_image(restored_img, scene_out / "step2_deep.png")
        save_rgb_image(restored_img, scene_out / "step2_restored.png")
        for method, image in (("nlm", nlm_img), ("bilateral", bilateral_img)):
            save_rgb_image(crop_roi(image, res_primary.roi), scene_out / f"step2_{method}_crop.png")
        for crop_key, crop_img in res_primary.crops.items():
            save_rgb_image(crop_img, scene_out / f"step2_{crop_key}.png")
        if res_primary.error_maps is not None:
            for err_key, err_img in res_primary.error_maps.items():
                save_rgb_image(err_img, scene_out / f"step2_{err_key}.png")
        if res_primary.clean_aligned is not None:
            save_rgb_image(res_primary.clean_aligned, scene_out / "step2_clean_aligned.png")

        combined_metrics: dict[str, dict[str, float]] | None = None
        deltas: dict[str, dict[str, float]] | None = None
        if res_primary.metrics is not None:
            nlm_m = (
                res_primary.metrics["baseline"]
                if primary_baseline == "nlm"
                else (res_secondary.metrics["baseline"] if res_secondary.metrics is not None else None)
            )
            bilat_m = (
                res_primary.metrics["baseline"]
                if primary_baseline == "bilateral"
                else (res_secondary.metrics["baseline"] if res_secondary.metrics is not None else None)
            )
            deg_m = res_primary.metrics["degraded"]
            deep_m = res_primary.metrics["deep"]
            combined_metrics = {
                "degraded": deg_m,
                "bilateral": bilat_m if bilat_m is not None else deg_m,
                "nlm": nlm_m if nlm_m is not None else deg_m,
                "deep": deep_m,
            }
            deltas = {
                "deep_vs_degraded": {
                    "psnr_db": round(deep_m["psnr"] - deg_m["psnr"], 2),
                    "ssim": round(deep_m["ssim"] - deg_m["ssim"], 4),
                },
                "deep_vs_nlm": {
                    "psnr_db": round(deep_m["psnr"] - combined_metrics["nlm"]["psnr"], 2),
                    "ssim": round(deep_m["ssim"] - combined_metrics["nlm"]["ssim"], 4),
                },
                "deep_vs_bilateral": {
                    "psnr_db": round(deep_m["psnr"] - combined_metrics["bilateral"]["psnr"], 2),
                    "ssim": round(deep_m["ssim"] - combined_metrics["bilateral"]["ssim"], 4),
                },
            }

        # --- Step 3: Depth estimation & soft-mask bokeh ---
        t3a = time.perf_counter()
        depth_map = estimate_depth(restored_img)
        depth_estimate_ms = round((time.perf_counter() - t3a) * 1000.0, 2)

        depth_params = {
            "blur_strength": float(blur_strength),
            "focus_threshold": 0.50,
            "feather_width": 0.18,
            "invert_focus": False,
            "bg_desaturate": 0.15,
        }
        t3b = time.perf_counter()
        effect = apply_depth_effect(restored_img, depth_map, **depth_params)
        depth_effect_ms = round((time.perf_counter() - t3b) * 1000.0, 2)

        save_rgb_image(effect.depth_vis, scene_out / "step3_depth_vis.png")
        save_rgb_image(effect.soft_mask_vis, scene_out / "step3_soft_mask.png")
        save_rgb_image(effect.boundary_vis, scene_out / "step3_boundary.png")
        save_rgb_image(effect.effect_image, scene_out / "step3_depth_effect.png")

        # --- Step 4: Isolated SemanticArchive ---
        base_id = _sanitize_id(scene.scene_id)
        item_id = base_id
        suffix = 2
        while item_id in used_item_ids:
            item_id = f"{base_id[:58]}_{suffix}"
            suffix += 1
        used_item_ids.add(item_id)

        t4 = time.perf_counter()
        archive.add_item(
            restored_img=restored_img,
            depth_effect_img=effect.effect_image,
            title=scene.title,
            metadata={
                "scene_id": scene.scene_id,
                "source": scene.source,
                "alignment_status": alignment.status,
                "used_reference_fallback": used_fallback,
                "restoration_source": "deep",
                "metrics": combined_metrics,
                "depth_params": depth_params,
                "suggested_queries": scene.suggested_queries,
            },
            index_source="restored",
            item_id=item_id,
        )
        archive_add_ms = round((time.perf_counter() - t4) * 1000.0, 2)

        for q in scene.suggested_queries:
            archived_queries.append((scene.scene_id, item_id, q))

        scene_reports.append(
            {
                "scene_id": scene.scene_id,
                "title": scene.title,
                "source": scene.source,
                "num_views": len(images),
                "has_clean_gt": clean_gt_img is not None,
                "output_dir": _report_path(scene_out),
                "step1_alignment": {
                    "status": alignment.status,
                    "reason": alignment.reason,
                    "reference_index": alignment.reference_index,
                    "used_reference_fallback": used_fallback,
                    "stats": alignment.stats,
                    "runtime_ms": step1_ms,
                },
                "step2_restoration": {
                    "primary_baseline": primary_baseline,
                    "baseline_strength": float(baseline_strength),
                    "synthetic_sigma": float(synthetic_sigma),
                    "restored_source": "deep",
                    "image_size": [int(res_primary.degraded_image.shape[1]), int(res_primary.degraded_image.shape[0])],
                    "roi": list(res_primary.roi),
                    "metrics": combined_metrics,
                    "improvements": deltas,
                    "gt_alignment_note": res_primary.gt_alignment_note,
                    "runtime_ms": step2_ms,
                },
                "step3_depth": {
                    "source": "deep",
                    "model_id": DEPTH_MODEL_ID,
                    "params": depth_params,
                    "focus_fraction": float((effect.soft_mask >= 0.5).mean()),
                    "depth_estimate_ms": depth_estimate_ms,
                    "depth_effect_ms": depth_effect_ms,
                    "total_ms": round(depth_estimate_ms + depth_effect_ms, 2),
                },
                "archived_item_id": item_id,
                "archive_add_ms": archive_add_ms,
            }
        )

    collection_zip_path: Path | None = None
    query_results: list[dict[str, Any]] = []
    if archive.count() > 0:
        collection_zip_path = archive.export_zip(output_dir / "collection.zip")
        for expected_scene_id, expected_item_id, query in archived_queries:
            t_q = time.perf_counter()
            hits = archive.search(query, top_k=min(10, archive.count()))
            q_ms = round((time.perf_counter() - t_q) * 1000.0, 2)
            top1 = hits[0] if hits else None
            query_results.append(
                {
                    "query": query,
                    "expected_scene_id": expected_scene_id,
                    "expected_item_id": expected_item_id,
                    "top1_item_id": top1.item.item_id if top1 else None,
                    "top1_scene_id": top1.item.metadata.get("scene_id") if top1 else None,
                    "top1_cosine": top1.cosine_similarity if top1 else 0.0,
                    "top1_match_score": top1.match_score if top1 else 0.0,
                    "hit_top1": bool(top1 is not None and top1.item.item_id == expected_item_id),
                    "query_ms": q_ms,
                    "hits": [
                        {
                            "rank": rank,
                            "item_id": h.item.item_id,
                            "scene_id": h.item.metadata.get("scene_id"),
                            "title": h.item.title,
                            "cosine_similarity": h.cosine_similarity,
                            "match_score": h.match_score,
                        }
                        for rank, h in enumerate(hits, start=1)
                    ],
                }
            )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": get_device_info(),
        "config": {
            "input_dir": _report_path(input_dir),
            "output_dir": _report_path(output_dir),
            "baseline": primary_baseline,
            "baseline_strength": float(baseline_strength),
            "synthetic_sigma": float(synthetic_sigma),
            "blur_strength": float(blur_strength),
            "detector": detector,
            "allow_reference_fallback": bool(allow_reference_fallback),
        },
        "counts": {
            "total_scenes": len(scene_reports),
            "archived_scenes": archive.count(),
            "rejected_scenes": sum(
                1 for s in scene_reports if s["step1_alignment"]["status"] == "rejected"
            ),
            "skipped_entries": len(skipped),
        },
        "skipped": skipped,
        "scenes": scene_reports,
        "step4_archive": {
            "archive_dir": _report_path(archive_dir),
            "collection_zip": _report_path(collection_zip_path) if collection_zip_path is not None else None,
            "model_id": active_embedder.model_id,
            "item_count": archive.count(),
            "queries_run": len(query_results),
            "queries_top1_hits": sum(1 for q in query_results if q["hit_top1"]),
            "queries": query_results,
        },
    }

    _write_json(output_dir / "evaluation_summary.json", summary)
    (output_dir / "summary.md").write_text(render_summary_markdown(summary), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Đánh giá 4 bước cho bộ ảnh tự chụp thực tế (không làm thay đổi data/samples hay data/archive)."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR, help="Thư mục chứa các cảnh ảnh thực.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR, help="Thư mục xuất kết quả cô lập.")
    parser.add_argument(
        "--synthetic-sigma",
        type=float,
        default=0.0,
        help="Độ lệch chuẩn nhiễu Gaussian giả lập trên ảnh sạch (mặc định 0.0 = tắt).",
    )
    parser.add_argument(
        "--baseline",
        choices=("nlm", "bilateral"),
        default="nlm",
        help="Baseline chính để xuất step2_baseline.png (cả NLM và Bilateral vẫn được chạy).",
    )
    parser.add_argument("--baseline-strength", type=float, default=10.0, help="Cường độ lọc baseline (mặc định 10.0).")
    parser.add_argument("--blur-strength", type=float, default=16.0, help="Độ mờ hậu cảnh bokeh Bước 3 (mặc định 16.0).")
    parser.add_argument("--detector", choices=("sift", "orb"), default="sift", help="Bộ đặc trưng Bước 1 (mặc định sift).")
    parser.add_argument(
        "--allow-reference-fallback",
        action="store_true",
        help="Nếu Bước 1 bị rejected, tiếp tục Bước 2-4 bằng ảnh tham chiếu giống nút trên UI.",
    )
    parser.add_argument(
        "--check-empty",
        action="store_true",
        help="Chỉ kiểm tra thư mục đầu vào có ảnh thực chưa và thoát sạch (exit code 0).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.check_empty:
        scenes, skipped = discover_scenes(args.input)
        if not scenes:
            print(format_empty_instructions(args.input, skipped))
        else:
            print(f"[OK] Đã phát hiện {len(scenes)} cảnh sẵn sàng trong {args.input}:")
            for s in scenes:
                gt_tag = " + clean_gt" if s.clean_gt is not None else ""
                print(f"  - {s.scene_id}: {len(s.views)} ảnh{gt_tag} ({s.source})")
        return 0

    summary = evaluate_real_photos(
        input_dir=args.input,
        output_dir=args.output,
        synthetic_sigma=args.synthetic_sigma,
        baseline=args.baseline,
        baseline_strength=args.baseline_strength,
        blur_strength=args.blur_strength,
        detector=args.detector,
        allow_reference_fallback=args.allow_reference_fallback,
    )
    if summary is None:
        return 0

    print(
        f"[OK] Hoàn tất đánh giá {summary['counts']['total_scenes']} cảnh "
        f"(lưu kho: {summary['counts']['archived_scenes']}, rejected: {summary['counts']['rejected_scenes']})."
    )
    print(f"  - JSON: {args.output / 'evaluation_summary.json'}")
    print(f"  - Markdown: {args.output / 'summary.md'}")
    if summary["step4_archive"]["collection_zip"]:
        print(f"  - ZIP: {summary['step4_archive']['collection_zip']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
