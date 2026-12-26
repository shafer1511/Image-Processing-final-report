"""Build the curated 18-scene real-photo showcase archive ZIP for Step 4."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "models_cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from studio import glare
from studio.alignment import align_and_stitch
from studio.depth_effects import apply_depth_effect, estimate_depth, suggest_focus_threshold
from studio.image_io import load_rgb_image, resize_max_dim
from studio.photo_restore import restore_photo
from studio.semantic_archive import SemanticArchive

REAL_DIR = ROOT / "data" / "real_photos"
DEFAULT_OUT = ROOT / "examples_output" / "real_photos" / "showcase_collection.zip"

SCENES: list[dict[str, object]] = [
    {
        "item_id": "real_desk_3view",
        "title": "Bàn học",
        "views": [
            "desk_3view/bottle_laptop01.png",
            "desk_3view/bottle_laptop02.png",
            "desk_3view/bottle_laptop03.png",
        ],
        "queries": [
            "máy tính xách tay và các chai nước trên bàn gỗ",
            "a laptop and water bottles on a wooden table",
        ],
    },
    {
        "item_id": "real_subject_depth_1view",
        "title": "Phòng họp",
        "views": ["subject_depth_1view/meeting_room.png"],
        "queries": [
            "phòng họp có bàn dài và nhiều ghế đen",
            "a meeting room with a long table and black chairs",
        ],
    },
    {
        "item_id": "real_window_1view",
        "title": "Khung cửa sổ",
        "views": ["window_1view/sunset_window.png"],
        "queries": [
            "nhìn qua cửa sổ thấy các tòa nhà lúc hoàng hôn",
            "buildings at sunset seen through a window",
        ],
    },
    {
        "item_id": "real_outdoor_1view",
        "title": "Cầu qua sông",
        "views": ["outdoor_1view/bridge_reflection.png"],
        "queries": [
            "cây cầu sáng đèn phản chiếu trên sông vào ban đêm",
            "a brightly lit bridge reflected in the river at night",
        ],
    },
    {
        "item_id": "real_lowlight_1view",
        "title": "Đèn đỏ",
        "views": ["lowlight_1view/red_light_wet_road.png"],
        "queries": [
            "đèn giao thông màu đỏ trên đường ướt ban đêm",
            "a red traffic light over a wet road at night",
        ],
    },
    {
        "item_id": "real_study_desk_laptop_3view",
        "title": "Bàn tự học hành lang (3 góc)",
        "views": [
            "multiview_tests/study_desk_laptop_3view/study_desk_laptop_01.jpg",
            "multiview_tests/study_desk_laptop_3view/study_desk_laptop_02.jpg",
            "multiview_tests/study_desk_laptop_3view/study_desk_laptop_03.jpg",
        ],
        "queries": [
            "bàn gỗ tự học ngoài hành lang có laptop và chuột máy tính",
            "a wooden hallway study desk with laptops, a gaming mouse, and a backpack",
        ],
    },
    {
        "item_id": "real_hallway_bench_3view",
        "title": "Hành lang khu tự học (3 góc)",
        "views": [
            "multiview_tests/hallway_bench_3view/hallway_bench_01.jpg",
            "multiview_tests/hallway_bench_3view/hallway_bench_02.jpg",
            "multiview_tests/hallway_bench_3view/hallway_bench_03.jpg",
        ],
        "queries": [
            "hành lang khu tự học có cột bê tông, ghế băng và cửa sổ lưới",
            "university corridor study area with beige pillar, wooden bench, and barred windows",
        ],
    },
    {
        "item_id": "real_vaulted_gallery",
        "title": "Hành lang mái vòm",
        "views": ["_classified/architecture/vaulted_gallery.jpg"],
        "queries": [
            "hành lang tòa nhà cao tầng có mái vòm cong che bên trên",
            "multi-story building gallery looking up at a long curved metal skylight roof",
        ],
    },
    {
        "item_id": "real_atrium_balconies",
        "title": "Ban công giếng trời",
        "views": ["_classified/architecture/atrium_balconies.jpg"],
        "queries": [
            "các tầng ban công xếp chồng nhìn từ dưới lên trong giếng trời tòa nhà",
            "upward view of stacked cream concrete balconies and wall fans inside a building atrium",
        ],
    },
    {
        "item_id": "real_blue_car",
        "title": "Ô tô xanh trong hầm",
        "views": ["_classified/parking/blue_car.jpg"],
        "queries": [
            "phần đầu xe ô tô màu xanh dương đậu trong bãi đỗ xe tầng hầm",
            "front close-up of a metallic blue SUV parked inside an indoor parking garage",
        ],
    },
    {
        "item_id": "real_motorbikes_zone_7",
        "title": "Hầm gửi xe máy",
        "views": ["_classified/parking/motorbikes_zone_7.jpg"],
        "queries": [
            "hầm gửi xe máy đông đúc có cột biển báo khu 7 và hướng dẫn lối ra",
            "underground motorbike parking garage with rows of scooters and a blue zone 7 exit pillar",
        ],
    },
    {
        "item_id": "real_illuminated_boat",
        "title": "Tàu nhà hàng trên sông",
        "views": ["_classified/riverfront/illuminated_boat.jpg"],
        "queries": [
            "con tàu nhà hàng sáng đèn có ba cánh buồm tím neo đậu trên sông ban đêm",
            "illuminated multi-deck restaurant boat with purple-lit sails floating on a dark river at night",
        ],
    },
    {
        "item_id": "real_skyline_twilight",
        "title": "Thành phố ven sông đêm",
        "views": ["_classified/riverfront/skyline_twilight.jpg"],
        "queries": [
            "toàn cảnh tòa nhà cao tầng và cầu sáng đèn phản chiếu trên mặt sông rộng ban đêm",
            "wide city skyline and illuminated arched bridge reflecting across dark river water at night",
        ],
    },
    {
        "item_id": "real_cinema_entrance",
        "title": "Lối vào rạp chiếu phim",
        "views": ["_classified/indoors/cinema_entrance.jpg"],
        "queries": [
            "sảnh lối vào rạp chiếu phim CGV trong trung tâm thương mại có áp phích phim lớn",
            "indoor mall cinema entrance with lit CGV marquee sign and large illuminated movie poster",
        ],
    },
    {
        "item_id": "real_night_riders_in_rain",
        "title": "Dừng đèn đỏ đêm mưa",
        "views": ["_classified/traffic/night_riders_in_rain.jpg"],
        "queries": [
            "người chạy xe máy mặc áo mưa dừng chờ đèn đỏ trên đường ướt ban đêm",
            "motorcyclists in raincoats stopped at a red traffic light on a wet street at night",
        ],
    },
    {
        "item_id": "real_rush_hour_under_bridge",
        "title": "Kẹt xe dưới cầu vượt",
        "views": ["_classified/traffic/rush_hour_under_bridge.jpg"],
        "queries": [
            "ô tô và xe máy dừng đèn đỏ đông đúc bên cạnh cầu vượt bê tông ban ngày",
            "daytime rush hour traffic of cars and motorbikes waiting beside an elevated concrete overpass",
        ],
    },
    {
        "item_id": "real_tree_avenue",
        "title": "Đường rợp bóng cây xanh",
        "views": ["_classified/shared/tree_avenue_01.jpg"],
        "queries": [
            "con đường nhựa rộng rợp bóng tán cây xanh hai bên có nắng chiếu xuyên qua",
            "sunlit wide asphalt road lined with lush green canopy trees casting dappled shadows",
        ],
    },
    {
        "item_id": "real_sunset_rooftops",
        "title": "Hoàng hôn trên mái nhà",
        "views": ["_classified/city/sunset_rooftops.jpg"],
        "queries": [
            "bầu trời hoàng hôn màu cam nhạt trên dãy mái nhà thành phố và cột ăng-ten",
            "soft orange sunset sky above dark urban rooftops and a telecommunications tower silhouette",
        ],
    },
]

VERIFICATION_QUERIES: list[tuple[str, str]] = [
    ("con tàu nhà hàng sáng đèn có cánh buồm trên sông ban đêm", "real_illuminated_boat"),
    ("front close-up of a blue car parked inside an indoor parking garage", "real_blue_car"),
    ("máy tính xách tay và các chai nước trên bàn gỗ", "real_desk_3view"),
    ("underground motorbike parking garage with rows of scooters", "real_motorbikes_zone_7"),
    ("đường nhựa rợp bóng tán cây xanh hai bên", "real_tree_avenue"),
    ("indoor cinema entrance with lit sign and movie poster", "real_cinema_entrance"),
]


def _process_scene(
    spec: dict[str, object],
    *,
    max_single: int,
    max_merged: int,
    use_glare: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    rel_views = [str(v) for v in spec["views"]]  # type: ignore[index]
    if len(rel_views) == 1:
        raw = load_rgb_image(REAL_DIR / rel_views[0], max_dim=max_single)
        work_img = raw
        valid_pixels = np.ones(work_img.shape[:2], dtype=bool)
        align_status = "single_passthrough"
        projection = "single"
    else:
        views = [load_rgb_image(REAL_DIR / rel, max_dim=1280) for rel in rel_views]
        aligned = align_and_stitch(views, detector="sift")
        if aligned.status != "accepted" or aligned.merged_image is None:
            raise RuntimeError(f"Alignment failed for {spec['item_id']}: {aligned.status} - {aligned.reason}")
        work_img = resize_max_dim(aligned.merged_image, max_dim=max_merged)
        if aligned.valid_pixels is not None and aligned.valid_pixels.shape != work_img.shape[:2]:
            valid_pixels = (
                cv2.resize(
                    aligned.valid_pixels.astype(np.uint8),
                    (work_img.shape[1], work_img.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
            )
        else:
            valid_pixels = (
                aligned.valid_pixels
                if aligned.valid_pixels is not None
                else np.ones(work_img.shape[:2], dtype=bool)
            )
        align_status = aligned.status
        projection = str(aligned.stats.get("projection", "homography"))

    y_ch = cv2.cvtColor(work_img.astype(np.float32), cv2.COLOR_RGB2YCrCb)[..., 0]
    median_luma = float(np.median(y_ch[valid_pixels])) if valid_pixels.any() else 0.0
    glare_info: dict[str, object] = {"status": "skipped"}
    restore_input = work_img
    if use_glare:
        maps, glare_info = glare.plan(
            work_img,
            mode="auto",
            halo=80.0,
            streak=95.0,
            median=median_luma,
        )
        if maps is not None and glare_info.get("status") == "applied":
            restore_input = glare.apply_glare(
                work_img,
                maps,
                halo=float(glare_info["halo"]),
                streak=float(glare_info["streak"]),
                valid_pixels=valid_pixels,
            )

    restored, photo_meta = restore_photo(
        restore_input,
        mode="auto",
        strength=55.0,
        shadows=65.0,
        valid_pixels=valid_pixels,
    )
    depth = estimate_depth(restored)
    thresh = suggest_focus_threshold(depth)
    effect = apply_depth_effect(
        restored,
        depth,
        blur_strength=18.0,
        focus_threshold=thresh,
        feather_width=0.18,
        bg_desaturate=0.15,
    )
    meta = {
        "pipeline_version": 2,
        "source_type": "real_photo",
        "restoration_source": "photo",
        "alignment_status": align_status,
        "projection": projection,
        "suggested_queries": list(spec["queries"]),  # type: ignore[arg-type]
        "photo_restore": photo_meta,
        "glare": glare_info,
        "depth_params": {
            "blur_strength": 18.0,
            "focus_threshold": round(thresh, 3),
            "feather_width": 0.18,
            "bg_desaturate": 0.15,
            "invert_focus": False,
        },
    }
    return restored, effect.effect_image, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-single", type=int, default=960)
    parser.add_argument("--max-merged", type=int, default=1080)
    parser.add_argument("--no-glare", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    use_glare = (not args.no_glare) and glare.is_available()
    print(f"Building {len(SCENES)} showcase scenes (max_single={args.max_single}, max_merged={args.max_merged}, glare={use_glare})...")

    with tempfile.TemporaryDirectory(prefix="studio_showcase_build_") as build_tmp, tempfile.TemporaryDirectory(
        prefix="studio_showcase_verify_"
    ) as verify_tmp:
        archive = SemanticArchive(Path(build_tmp))
        for idx, spec in enumerate(SCENES, start=1):
            st = time.monotonic()
            restored, depth_effect, meta = _process_scene(
                spec,
                max_single=args.max_single,
                max_merged=args.max_merged,
                use_glare=use_glare,
            )
            archive.add_item(
                restored_img=restored,
                depth_effect_img=depth_effect,
                title=str(spec["title"]),
                metadata=meta,
                index_source="restored",
                item_id=str(spec["item_id"]),
            )
            dt = time.monotonic() - st
            print(
                f"  [{idx:02d}/{len(SCENES)}] {spec['item_id']:30s} {restored.shape[1]}x{restored.shape[0]} "
                f"proj={meta['projection']:16s} glare={meta['glare'].get('status')} ({dt:.1f}s)",
                flush=True,
            )

        archive.export_zip(args.out)
        size_mb = args.out.stat().st_size / (1024 * 1024)
        print(f"Exported {args.out} ({size_mb:.2f} MB, {archive.count()} items, {time.monotonic() - t0:.1f}s total)")

        check_archive = SemanticArchive(Path(verify_tmp))
        imported = check_archive.import_zip(args.out, rebuild=True)
        assert imported == len(SCENES), f"Expected {len(SCENES)} imported items, got {imported}"
        print("\n=== Bilingual Search Verification ===")
        for query, expected_id in VERIFICATION_QUERIES:
            hits = check_archive.search(query, top_k=3)
            ids = [h.item.item_id for h in hits]
            rank = ids.index(expected_id) + 1 if expected_id in ids else -1
            status = f"TOP-{rank}" if rank > 0 else "MISS"
            print(f"  [{status:5s}] expected={expected_id:24s} got={ids} | q={query!r}")
            assert 1 <= rank <= 3, f"Query {query!r} missed Top-3 for {expected_id}: {ids}"


if __name__ == "__main__":
    main()
