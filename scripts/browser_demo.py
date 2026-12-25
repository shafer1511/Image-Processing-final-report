"""Exercise real browser flows, capture screenshots, and record a subtitled local demo."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / "models_cache/playwright"))

FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
]


def _load_subtitle_font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size=size)
    raise FileNotFoundError(f"No Vietnamese-capable TrueType font found in {FONT_CANDIDATES}")


def _render_subtitle_bar(text: str, width: int, bar_height: int = 76) -> tuple[np.ndarray, np.ndarray]:
    """Render a translucent dark subtitle strip with UTF-8 Vietnamese text via PIL.

    Returns (bar_bgr_float32, alpha_float32_hw1) ready for fast NumPy blending.
    """
    canvas = Image.new("RGBA", (width, bar_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # Rounded dark pill near bottom with subtle sky-blue top accent bar.
    pad_x = 24
    draw.rounded_rectangle(
        [(pad_x, 4), (width - pad_x, bar_height - 8)],
        radius=12,
        fill=(15, 23, 42, 222),
        outline=(56, 189, 248, 210),
        width=2,
    )

    max_text_width = width - 2 * pad_x - 48
    font_size = 26
    font = _load_subtitle_font(font_size)
    while font_size > 16:
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) <= max_text_width:
            break
        font_size -= 2
        font = _load_subtitle_font(font_size)

    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    tx = (width - text_w) // 2 - bbox[0]
    ty = 4 + ((bar_height - 12) - text_h) // 2 - bbox[1]

    # Subtle drop shadow for crisp readability
    draw.text((tx + 1, ty + 2), text, font=font, fill=(0, 0, 0, 200))
    draw.text((tx, ty), text, font=font, fill=(248, 250, 252, 255))

    rgba = np.asarray(canvas, dtype=np.float32)
    # PIL is RGB -> convert to BGR to match OpenCV frames
    bgr = rgba[..., [2, 1, 0]]
    alpha = (rgba[..., 3:4]) / 255.0
    return bgr, alpha


def _caption_for_time(t_sec: float, cues: list[tuple[float, str]]) -> str:
    active = cues[0][1] if cues else ""
    for cue_t, text in cues:
        if t_sec >= cue_t:
            active = text
        else:
            break
    return active


def _encode_subtitled_mp4(
    webm_path: Path,
    mp4_path: Path,
    cues: list[tuple[float, str]],
    total_wall_sec: float,
) -> dict[str, float | int]:
    """Transcode Playwright WebM to MP4 while burning sharp UTF-8 Vietnamese subtitles."""
    # Pass 1: inspect frame count, dimensions, and presentation timestamps.
    probe = cv2.VideoCapture(str(webm_path))
    assert probe.isOpened(), f"Cannot open recorded browser video: {webm_path}"
    raw_fps = float(probe.get(cv2.CAP_PROP_FPS) or 25.0)
    if raw_fps <= 1.0 or raw_fps > 120.0:
        raw_fps = 25.0
    width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_pts_sec: list[float] = []
    while True:
        ok, _ = probe.read()
        if not ok:
            break
        pts_ms = float(probe.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        frame_pts_sec.append(pts_ms / 1000.0)
    probe.release()

    total_frames = len(frame_pts_sec)
    assert total_frames > 0, "Recorded browser video contains zero frames"

    # Decide timestamp source: use valid monotonic WebM PTS if it tracks wall time; else map linearly.
    max_pts = max(frame_pts_sec) if frame_pts_sec else 0.0
    use_pts = max_pts >= max(1.0, total_wall_sec * 0.45) and max_pts <= total_wall_sec * 1.65

    # Choose a smooth, comfortable playback FPS (avoid 5x speedups on VFR WebM).
    # Target ~15-25 fps when frames are dense, or slow down to >= 8 fps if WebM dropped idle frames.
    out_fps = raw_fps
    nominal_duration = total_frames / out_fps
    if nominal_duration < min(18.0, total_wall_sec * 0.6):
        target_dur = max(20.0, min(total_wall_sec, 48.0))
        out_fps = max(8.0, min(25.0, total_frames / target_dur))

    bar_height = 76
    overlay_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for _, text in cues:
        if text not in overlay_cache:
            overlay_cache[text] = _render_subtitle_bar(text, width=width, bar_height=bar_height)

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = mp4_path.with_suffix(".tmp.mp4")
    capture = cv2.VideoCapture(str(webm_path))
    assert capture.isOpened(), f"Cannot reopen recorded video: {webm_path}"
    writer = cv2.VideoWriter(
        str(tmp_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps,
        (width, height),
    )
    assert writer.isOpened(), f"Cannot initialize MP4 writer: {tmp_mp4}"

    written = 0
    y0 = height - bar_height
    try:
        idx = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if use_pts and idx < total_frames:
                t_sec = frame_pts_sec[idx]
            else:
                t_sec = (idx / max(1, total_frames - 1)) * total_wall_sec
            caption = _caption_for_time(t_sec, cues)
            if caption:
                bar_bgr, alpha = overlay_cache[caption]
                roi = frame[y0:height, 0:width].astype(np.float32)
                blended = roi * (1.0 - alpha) + bar_bgr * alpha
                frame[y0:height, 0:width] = np.clip(blended, 0, 255).astype(np.uint8)
            writer.write(frame)
            written += 1
            idx += 1
    finally:
        capture.release()
        writer.release()

    # Verify the written MP4 opens and decodes frames cleanly before replacing target.
    verify_cap = cv2.VideoCapture(str(tmp_mp4))
    assert verify_cap.isOpened(), "Encoded MP4 cannot be opened by OpenCV"
    verified_frames = int(verify_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok_first, first_frame = verify_cap.read()
    verify_cap.release()
    assert ok_first and first_frame is not None and verified_frames >= written - 2, (
        f"Encoded MP4 verification failed: ok={ok_first}, verified={verified_frames}, written={written}"
    )

    tmp_mp4.replace(mp4_path)
    return {
        "width": width,
        "height": height,
        "frames": written,
        "fps": round(out_fps, 2),
        "duration_sec": round(written / out_fps, 2),
        "wall_clock_sec": round(total_wall_sec, 2),
        "used_webm_pts": bool(use_pts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8012")
    parser.add_argument("--output", type=Path, default=ROOT / "examples_output/verified")
    parser.add_argument("--video-out", type=Path, default=ROOT / "docs/demo.mp4")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    success = args.output / "astronaut_3view"
    errors = args.output / "error_different_scenes"
    success.mkdir(parents=True, exist_ok=True)
    errors.mkdir(parents=True, exist_ok=True)

    collection_zip = args.output / "collection.zip"
    if not collection_zip.is_file():
        collection_zip = ROOT / "examples_output/verified/collection.zip"
    assert collection_zip.is_file(), f"Missing verified collection ZIP for multi-scene demo: {collection_zip}"

    failures: list[str] = []
    cues: list[tuple[float, str]] = []
    multiscene_results: dict[str, object] = {}

    with tempfile.TemporaryDirectory(prefix="studio_demo_rec_") as rec_tmp:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1440, "height": 1000},
                record_video_dir=rec_tmp,
                record_video_size={"width": 1440, "height": 1000},
            )
            t0 = time.monotonic()

            def mark(caption: str) -> None:
                cues.append((round(time.monotonic() - t0, 3), caption))

            def snap(dest: Path) -> None:
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=str(dest), full_page=True)

            page = context.new_page()
            page.set_default_timeout(180000)
            page.on("pageerror", lambda err: failures.append(str(err)))

            # Phase 1: Startup + empty archive export check
            mark("[1/8] Khởi động Studio · Kiểm tra lỗi xuất kho rỗng (HTTP 422)")
            page.goto(base_url)
            page.wait_for_load_state("networkidle")
            expect(page.locator("#pill-models")).to_contain_text("3/3")
            page.locator("#tab-step-4").click()
            page.locator("#btn-export-archive").click()
            expect(page.locator("#alert-title")).to_contain_text("Không thể xuất ZIP")
            assert page.url.rstrip("/") == base_url
            page.wait_for_timeout(1200)

            # Phase 2: One-click 4-step demo on astronaut_3view
            mark("[2/8] Bước 1–4 Demo 1 lần bấm: Ghép 3 góc nhìn Phi hành gia → DnCNN → Depth → SigLIP")
            page.locator("#tab-step-1").click()
            page.locator("#btn-demo-astronaut").click()
            expect(page.locator("#demo-progress")).to_contain_text("Đã lưu cảnh", timeout=240000)
            expect(page.locator("#search-results-wrap .hit-card")).to_have_count(1)
            page.wait_for_timeout(1000)

            # Phase 3: Step 2 restoration + synchronized ROI zoom
            mark("[3/8] Bước 2: So sánh NLM vs DnCNN & soi vùng chi tiết ROI đồng bộ")
            page.locator("#tab-step-2").click()
            expect(page.locator("#crop-deep")).to_be_visible()
            snap(success / "ui_step2.png")
            page.wait_for_timeout(1300)

            # Phase 4: Step 3 real-time depth bokeh slider
            mark("[4/8] Bước 3: Chỉnh cường độ làm mờ hậu cảnh Depth-Anything-V2 thời gian thực")
            page.locator("#tab-step-3").click()
            expect(page.locator("#img-s3-effect")).to_be_visible()
            snap(success / "ui_step3.png")
            # Rapid slider input must settle at the final value.
            page.locator("#depth-blur").evaluate(
                "e => {for (const v of [2, 28, 12]) {e.value=v; e.dispatchEvent(new Event('input', {bubbles:true}));}}"
            )
            page.wait_for_function("state.step3?.params.blur_strength === 12 && !state.depthPending")
            page.wait_for_timeout(1300)

            # Phase 5: Step 4 ZIP export + Multi-scene 4-scene import + VI/EN multilingual search
            mark("[5/8] Bước 4: Nhập bộ sưu tập 4 cảnh & Tìm kiếm ngữ nghĩa Việt–Anh đa cảnh")
            page.locator("#tab-step-4").click()
            with page.expect_download() as download:
                page.locator("#btn-export-archive").click()
            download.value.save_as(str(args.output / "browser_collection.zip"))

            page.locator("#input-import-zip").set_input_files(str(collection_zip))
            expect(page.locator("#loading-overlay")).to_be_hidden(timeout=240000)
            page.wait_for_function(
                "parseInt(document.getElementById('gallery-count').textContent || '0', 10) >= 4",
                timeout=60000,
            )
            gallery_count = int(page.locator("#gallery-count").inner_text().strip())

            # Vietnamese multi-scene query -> cat Top-1
            vi_query = "chú mèo lông màu cam nhìn gần"
            page.locator("#search-query").fill(vi_query)
            page.locator("#btn-search").click()
            expect(page.locator("#loading-overlay")).to_be_hidden(timeout=60000)
            page.wait_for_function(
                "document.querySelectorAll('#search-results-wrap .hit-card').length >= 4",
                timeout=60000,
            )
            vi_count = page.locator("#search-results-wrap .hit-card").count()
            vi_top1_header = page.locator("#search-results-wrap .hit-card").first.locator("strong").first.inner_text().strip()
            assert "mèo" in vi_top1_header.lower(), f"Expected cat at Top-1 for VI query, got: {vi_top1_header}"
            snap(success / "ui_search.png")
            page.locator("#search-results-wrap").scroll_into_view_if_needed()
            page.wait_for_timeout(1600)

            # English multi-scene query -> coffee Top-1
            en_query = "a cup of coffee on a saucer"
            page.locator("#search-query").fill(en_query)
            page.locator("#btn-search").click()
            expect(page.locator("#loading-overlay")).to_be_hidden(timeout=60000)
            page.wait_for_function(
                "document.querySelectorAll('#search-results-wrap .hit-card').length >= 4",
                timeout=60000,
            )
            en_count = page.locator("#search-results-wrap .hit-card").count()
            en_top1_header = page.locator("#search-results-wrap .hit-card").first.locator("strong").first.inner_text().strip()
            assert "cà phê" in en_top1_header.lower(), f"Expected coffee at Top-1 for EN query, got: {en_top1_header}"
            snap(success / "ui_search_en.png")
            page.locator("#search-results-wrap").scroll_into_view_if_needed()
            page.wait_for_timeout(1600)

            multiscene_results = {
                "imported_bundle": collection_zip.name,
                "gallery_count_after_import": gallery_count,
                "vi_query": vi_query,
                "vi_hit_cards": vi_count,
                "vi_top1_header": vi_top1_header,
                "en_query": en_query,
                "en_hit_cards": en_count,
                "en_top1_header": en_top1_header,
            }

            # State consistency: source change & restore invalidating Step 3
            page.locator("#tab-step-2").click()
            page.locator("#step2-forward-source").select_option("baseline")
            page.wait_for_function("state.step3?.source === 'baseline' && !state.depthPending")
            page.locator("#btn-run-step2").click()
            page.wait_for_function(
                "!state.step3 && document.getElementById('btn-archive-save').disabled && document.getElementById('loading-overlay').classList.contains('hidden')"
            )

            # Phase 6: Error case — different scenes rejected -> reference recovery
            mark("[6/8] Kiểm thử ca lỗi: 2 ảnh khác cảnh (Rejected) → Tiếp tục bằng ảnh tham chiếu")
            page.locator("#tab-step-1").click()
            page.locator('[data-sample-id="error_different_scenes"]').click()
            expect(page.locator("#step1-badge")).to_have_text("REJECTED")
            snap(errors / "ui_rejected.png")
            page.wait_for_timeout(1300)
            page.locator("#btn-use-reference").click()
            expect(page.locator("#step2-results")).to_be_visible()
            expect(page.locator("#loading-overlay")).to_be_hidden()
            snap(errors / "ui_recovered.png")
            page.wait_for_timeout(1200)

            # Phase 7: Error cases — empty query (HTTP 422) & missing weights (HTTP 503 simulated)
            mark("[7/8] Kiểm thử ca lỗi: Truy vấn trống (HTTP 422) & Thiếu weights (HTTP 503 mô phỏng)")
            page.locator("#tab-step-4").click()
            page.locator("#search-query").fill("   ")
            page.locator("#btn-search").click()
            expect(page.locator("#alert-title")).to_contain_text("Lỗi tìm kiếm")
            expect(page.locator("#search-results-wrap .hit-card")).to_have_count(0)
            snap(errors / "ui_empty_query.png")
            page.wait_for_timeout(1200)

            # A failed model response must show the server recovery hint.
            page.route(
                "**/api/session/*/restore",
                lambda route: route.fulfill(
                    status=503,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "error": "dncnn_missing",
                            "message": "Thiếu trọng số DnCNN",
                            "hint": "Chạy python scripts/download_models.py",
                        }
                    ),
                ),
            )
            page.locator("#tab-step-2").click()
            page.locator("#btn-run-step2").click()
            expect(page.locator("#alert-hint")).to_contain_text("download_models.py")
            snap(errors / "ui_missing_model_simulated.png")
            page.wait_for_timeout(1500)
            page.unroute("**/api/session/*/restore")

            # Finish with the automatic panorama produced from the three actual phone photos.
            mark("[8/8] Ba ảnh bàn học của nhóm · Giữ đúng tỉ lệ và tự chọn đường nối")
            page.locator("#tab-step-1").click()
            files = sorted((ROOT / "data/real_photos/desk_3view").glob("bottle_laptop*.png"))
            assert len(files) == 3
            page.locator("#input-files").set_input_files(files)
            with page.expect_response("**/api/session/start") as started:
                page.locator("#btn-run-step1").click()
            desk = started.value.json()
            assert desk["status"] == "accepted" and desk["stats"]["projection"] == "translation_seam"
            expect(page.locator("#step1-main-img")).to_have_attribute("src", desk["merged_image_url"])
            page.locator("#step1-main-img").evaluate("img => img.decode()")
            page.locator("#step1-results").evaluate("el => el.scrollIntoView({block: 'center'})")
            page.wait_for_timeout(4000)

            total_wall_sec = time.monotonic() - t0
            video = page.video
            context.close()
            video_path = Path(video.path())
            browser.close()

        assert not failures, failures
        video_stats = _encode_subtitled_mp4(
            webm_path=video_path,
            mp4_path=args.video_out,
            cues=cues,
            total_wall_sec=total_wall_sec,
        )

    payload = {
        "page_errors": failures,
        "checks": [
            "empty_export",
            "one_click_demo",
            "slider_latest",
            "download_zip",
            "multiscene_import",
            "multiscene_search_vi",
            "multiscene_search_en",
            "source_change",
            "restore_invalidates",
            "reference_recovery",
            "empty_query",
            "missing_model_simulated",
            "automatic_desk_panorama",
        ],
        "multiscene_demo": multiscene_results,
        "subtitles": [{"time_sec": t, "text": txt} for t, txt in cues],
        "video": video_stats,
    }
    (args.output / "browser_check.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Browser demo passed ({len(payload['checks'])} checks) -> {args.video_out} ({video_stats})")


if __name__ == "__main__":
    main()
