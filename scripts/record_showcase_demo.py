"""Record a comprehensive 10-chapter Vietnamese-subtitled showcase demo to a separate preview MP4."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / "models_cache/playwright"))

from scripts.browser_demo import _encode_subtitled_mp4


def _wait_for_server(url: str, timeout_sec: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_sec
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/status", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"Server at {url} did not become ready within {timeout_sec}s: {last_err}")


def _open_wipe_panel(page) -> None:
    page.evaluate(
        """() => {
            const el = document.getElementById('restore-wipe');
            const det = el && el.closest('details');
            if (det) det.open = true;
        }"""
    )


def _sweep_wipe_slider(page, positions: list[int], pause_ms: int = 750) -> None:
    for pos in positions:
        page.locator("#wipe-position").evaluate(
            f"e => {{ e.value = '{pos}'; e.dispatchEvent(new Event('input', {{ bubbles: true }})); }}"
        )
        page.wait_for_timeout(pause_ms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8014)
    parser.add_argument("--video-out", type=Path, default=ROOT / "dist/demo_preview_v2.mp4")
    parser.add_argument("--meta-out", type=Path, default=ROOT / "dist/demo_preview_v2.json")
    args = parser.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    failures: list[str] = []
    cues: list[tuple[float, str]] = []
    chapter_notes: dict[str, object] = {}

    desk_files = sorted((ROOT / "data/real_photos/desk_3view").glob("bottle_laptop*.png"))
    assert len(desk_files) == 3, f"Expected 3 desk images, found {len(desk_files)}"
    lowlight_file = ROOT / "data/real_photos/lowlight_1view/red_light_wet_road.png"
    meeting_file = ROOT / "data/real_photos/subject_depth_1view/meeting_room.png"
    real_collection = ROOT / "examples_output/real_photos/collection.zip"
    for p in (lowlight_file, meeting_file, real_collection):
        assert p.is_file(), f"Missing required demo asset: {p}"

    with tempfile.TemporaryDirectory(prefix="studio_showcase_rt_") as rt_tmp, tempfile.TemporaryDirectory(
        prefix="studio_showcase_rec_"
    ) as rec_tmp:
        env = dict(
            os.environ,
            PYTHONUTF8="1",
            HF_HOME=str(ROOT / "models_cache/huggingface"),
            HF_HUB_OFFLINE="1",
            STUDIO_RUNTIME_DIR=rt_tmp,
        )
        server_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "studio.app:app", "--host", "127.0.0.1", "--port", str(args.port)],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait_for_server(base_url, timeout_sec=45.0)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                context = browser.new_context(
                    viewport={"width": 1440, "height": 1000},
                    record_video_dir=rec_tmp,
                    record_video_size={"width": 1440, "height": 1000},
                )
                t0 = time.monotonic()

                def mark(caption: str) -> None:
                    ts = round(time.monotonic() - t0, 3)
                    cues.append((ts, caption))
                    print(f"[{ts:6.1f}s] {caption}", flush=True)

                page = context.new_page()
                page.set_default_timeout(240000)
                page.on("pageerror", lambda err: failures.append(str(err)))

                # Chapter 1: Startup + empty archive export check
                mark("[1/10] Khởi động Studio (CPU Offline) · Lỗi xuất kho rỗng (HTTP 422)")
                page.goto(base_url)
                page.wait_for_load_state("networkidle")
                expect(page.locator("#pill-models")).to_contain_text("3/3")
                expect(page.locator("#subject-model-status")).to_contain_text("sẵn sàng")
                page.wait_for_timeout(1200)
                page.locator("#tab-step-4").click()
                page.locator("#btn-export-archive").click()
                expect(page.locator("#alert-title")).to_contain_text("Không thể xuất ZIP")
                page.wait_for_timeout(1600)

                # Chapter 2: Real 3-view desk panorama + diagnostic tabs
                mark("[2/10] Bước 1: Ghép 3 ảnh thật bàn học · Giữ tỉ lệ & tab chẩn đoán")
                page.locator("#tab-step-1").click()
                page.locator("#input-files").set_input_files([str(p) for p in desk_files])
                with page.expect_response("**/api/session/start") as started:
                    page.locator("#btn-run-step1").click()
                desk = started.value.json()
                assert desk["status"] == "accepted" and desk["stats"]["projection"] == "translation_seam"
                expect(page.locator("#step1-badge")).to_have_text("ACCEPTED")
                page.locator("#step1-main-img").evaluate("img => img.decode()")
                page.locator("#step1-results").evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(2000)
                for tab_target in ("inliers", "warp_overlay", "valid_mask", "merged"):
                    page.locator(f'#step1-visual-tabs .vtab[data-target="{tab_target}"]').click()
                    page.locator("#step1-main-img").evaluate("img => img.decode()")
                    page.wait_for_timeout(1200)
                chapter_notes["desk_panorama"] = desk["stats"]

                # Chapter 3: Noisy sample (astronaut_3view) -> Step 2 NLM vs DnCNN + PSNR/SSIM + ROI
                mark("[3/10] Bước 2: Ảnh nhiễu (Astronaut 3 góc) · NLM vs DnCNN, PSNR/SSIM & ROI")
                page.evaluate("window.scrollTo(0, 0)")
                with page.expect_response("**/api/session/start") as astro_start:
                    page.locator('[data-sample-id="astronaut_3view"]').click()
                assert astro_start.value.json()["status"] == "accepted"
                with page.expect_response("**/restore"):
                    page.locator("#btn-goto-step2").click()
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=240000)
                expect(page.locator("#crop-deep")).to_be_visible(timeout=30000)
                expect(page.locator("#step2-metrics-wrap")).to_be_visible(timeout=30000)
                page.locator("#step2-metrics-wrap").evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(2200)
                _open_wipe_panel(page)
                page.locator("#wipe-source").select_option("deep")
                page.locator("#wipe-zoom").select_option("2")
                page.locator("#restore-wipe").evaluate("el => el.scrollIntoView({ block: 'center' })")
                _sweep_wipe_slider(page, [20, 80, 50], pause_ms=800)

                # Chapter 4: Low-light + glare real photo -> 2-scale denoise + Flare7K++ glare reduction
                mark("[4/10] Bước 2: Ảnh đêm lóa đèn · Lọc 2 tỉ lệ & giảm lóa Flare7K++")
                page.evaluate("window.scrollTo(0, 0)")
                page.locator("#tab-step-1").click()
                page.locator("#input-files").set_input_files(str(lowlight_file))
                with page.expect_response("**/api/session/start") as low_start:
                    page.locator("#btn-run-step1").click()
                assert low_start.value.json()["status"] == "single_passthrough"
                page.locator("#tab-step-2").click()
                page.locator("#photo-mode").select_option("auto")
                page.locator("#glare-mode").select_option("manual")
                with page.expect_response("**/restore") as low_restore:
                    page.locator("#btn-run-step2").click()
                low_json = low_restore.value.json()
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=240000)
                _open_wipe_panel(page)
                if low_json.get("before_glare_url"):
                    page.locator("#wipe-source").select_option("photo")
                    page.locator("#wipe-left").select_option("before_glare")
                else:
                    page.locator("#wipe-left").select_option("degraded")
                    page.locator("#wipe-source").select_option("photo")
                page.locator("#wipe-zoom").select_option("0")
                page.locator("#restore-wipe").evaluate("el => el.scrollIntoView({ block: 'center' })")
                _sweep_wipe_slider(page, [15, 85, 50], pause_ms=900)
                chapter_notes["lowlight_glare_applied"] = bool(low_json.get("before_glare_url"))

                # Chapter 5: Step 3 Depth [2%, 98%] + Otsu suggestion + anti-halo bokeh
                mark("[5/10] Bước 3: Độ sâu [2%, 98%], nút Gợi ý Otsu & Bokeh khử lem màu")
                page.evaluate("window.scrollTo(0, 0)")
                page.locator("#tab-step-1").click()
                page.locator("#input-files").set_input_files(str(meeting_file))
                with page.expect_response("**/api/session/start") as meet_start:
                    page.locator("#btn-run-step1").click()
                assert meet_start.value.json()["status"] == "single_passthrough"
                page.locator("#tab-step-2").click()
                page.locator("#photo-mode").select_option("denoise")
                with page.expect_response("**/restore"):
                    page.locator("#btn-run-step2").click()
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=240000)
                with page.expect_response("**/depth"):
                    page.locator("#btn-goto-step3").click()
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=240000)
                expect(page.locator("#img-s3-effect")).to_be_visible(timeout=30000)
                expect(page.locator("#btn-auto-thresh")).to_be_visible(timeout=30000)
                page.locator("#step3-results").evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(1800)
                page.evaluate("window.scrollTo(0, 0)")
                with page.expect_response("**/depth"):
                    page.locator("#btn-auto-thresh").click()
                page.wait_for_function("!state.depthPending && state.step3")
                page.locator("#depth-blur").evaluate(
                    "e => { e.value = '28'; e.dispatchEvent(new Event('input', { bubbles: true })); }"
                )
                page.wait_for_function("state.step3?.params?.blur_strength === 28 && !state.depthPending")
                page.locator("#step3-results").evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(2000)

                # Chapter 6: Step 3 IS-Net auto + MobileSAM interactive point selection
                mark("[6/10] Bước 3: Tách chủ thể IS-Net & chấm điểm MobileSAM (+ Giữ / − Loại)")
                page.evaluate("window.scrollTo(0, 0)")
                with page.expect_response("**/depth"):
                    page.locator("#depth-subject-mode").select_option("auto")
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=240000)
                page.wait_for_function("state.step3?.subject_mode === 'auto' && !state.depthPending")
                isnet_eff = page.evaluate("() => state.step3?.effective_subject_mode")
                page.locator("#step3-results").evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(2000)
                chapter_notes["isnet_effective_mode"] = isnet_eff

                page.evaluate("window.scrollTo(0, 0)")
                page.locator("#depth-subject-mode").select_option("points")
                expect(page.locator("#subject-picker-panel")).to_be_visible()
                picker_img = page.locator("#subject-picker-img")
                picker_img.evaluate("img => img.decode()")
                page.locator("#subject-picker-stage").evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(800)
                box = picker_img.bounding_box()
                assert box is not None and box["width"] > 50 and box["height"] > 50
                # Left-click keep point on table/chairs in the midground
                with page.expect_response("**/depth"):
                    page.mouse.click(box["x"] + box["width"] * 0.50, box["y"] + box["height"] * 0.58, button="left")
                page.wait_for_function(
                    "state.step3?.effective_subject_mode === 'points' && !state.depthPending && state.step3?.params?.subject_points?.length === 1"
                )
                page.wait_for_timeout(1200)
                # Right-click omit point on upper-left wall/foreground edge
                box2 = picker_img.bounding_box()
                assert box2 is not None
                with page.expect_response("**/depth"):
                    page.mouse.click(box2["x"] + box2["width"] * 0.14, box2["y"] + box2["height"] * 0.16, button="right")
                page.wait_for_function(
                    "state.step3?.effective_subject_mode === 'points' && !state.depthPending && state.step3?.params?.subject_points?.length === 2"
                )
                page.wait_for_timeout(1000)
                page.locator("#step3-results").evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(2300)

                # Chapter 7: State consistency — re-running Step 2 invalidates Step 3
                mark("[7/10] Nhất quán dữ liệu: Chạy lại Bước 2 tự hủy Bước 3 & khóa lưu kho")
                page.evaluate("window.scrollTo(0, 0)")
                page.locator("#tab-step-2").click()
                with page.expect_response("**/restore"):
                    page.locator("#btn-run-step2").click()
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=240000)
                page.wait_for_function("!state.step3 && document.getElementById('btn-archive-save').disabled")
                page.locator("#tab-step-3").click()
                expect(page.locator("#step3-results")).to_be_hidden(timeout=30000)
                page.wait_for_timeout(1400)

                # Chapter 8: Step 4 import 5 real scenes & VI/EN bilingual search
                mark("[8/10] Bước 4: Nhập kho 5 ảnh thật & tìm kiếm Việt–Anh đa cảnh")
                page.locator("#tab-step-4").click()
                with page.expect_response("**/api/archive/import"):
                    page.locator("#input-import-zip").set_input_files(str(real_collection))
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=240000)
                page.wait_for_function("parseInt(document.getElementById('gallery-count').textContent || '0', 10) >= 5")

                vi_query = "cây cầu sáng đèn phản chiếu trên sông vào ban đêm"
                page.locator("#search-query").fill(vi_query)
                with page.expect_response("**/api/archive/search"):
                    page.locator("#btn-search").click()
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=60000)
                page.wait_for_function("document.querySelectorAll('#search-results-wrap .hit-card').length >= 5")
                vi_top1 = page.locator("#search-results-wrap .hit-card").first.locator("strong").first.inner_text().strip()
                page.locator("#search-results-wrap").evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(2000)

                en_query = "a laptop and water bottles on a wooden table"
                page.locator("#search-query").fill(en_query)
                with page.expect_response("**/api/archive/search"):
                    page.locator("#btn-search").click()
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=60000)
                page.wait_for_function("document.querySelectorAll('#search-results-wrap .hit-card').length >= 5")
                en_top1 = page.locator("#search-results-wrap .hit-card").first.locator("strong").first.inner_text().strip()
                page.locator("#search-results-wrap").evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(2000)
                chapter_notes["search"] = {"vi_top1": vi_top1, "en_top1": en_top1}

                # Chapter 9: Error case — unrelated scenes rejected -> continue with reference image
                mark("[9/10] Ca lỗi: 2 ảnh khác cảnh (REJECTED) → Tiếp tục bằng ảnh tham chiếu")
                page.evaluate("window.scrollTo(0, 0)")
                page.locator("#tab-step-1").click()
                page.locator('[data-sample-id="error_different_scenes"]').click()
                expect(page.locator("#step1-badge")).to_have_text("REJECTED", timeout=30000)
                page.wait_for_timeout(1900)
                with page.expect_response("**/restore"):
                    page.locator("#btn-use-reference").click()
                expect(page.locator("#loading-overlay")).to_be_hidden(timeout=240000)
                expect(page.locator("#step2-results")).to_be_visible(timeout=30000)
                page.wait_for_timeout(1600)

                # Chapter 10: Error cases — empty query (422) & simulated missing model (503)
                mark("[10/10] Ca lỗi: Truy vấn trống (422) & thiếu weights (503 mô phỏng)")
                page.locator("#tab-step-4").click()
                page.locator("#search-query").fill("   ")
                page.locator("#btn-search").click()
                expect(page.locator("#alert-title")).to_contain_text("Lỗi tìm kiếm", timeout=15000)
                page.wait_for_timeout(1600)
                page.route(
                    "**/api/session/*/restore",
                    lambda route: route.fulfill(
                        status=503,
                        content_type="application/json",
                        body=json.dumps(
                            {
                                "error": "dncnn_missing",
                                "message": "Thiếu trọng số DnCNN (phản hồi mô phỏng)",
                                "hint": "Chạy python -m scripts.download_models",
                            }
                        ),
                    ),
                )
                page.locator("#tab-step-2").click()
                page.locator("#btn-run-step2").click()
                expect(page.locator("#alert-hint")).to_contain_text("download_models", timeout=15000)
                page.wait_for_timeout(2400)
                page.unroute("**/api/session/*/restore")

                total_wall_sec = time.monotonic() - t0
                video = page.video
                context.close()
                video_path = Path(video.path())
                browser.close()

            assert not failures, f"Browser page errors detected: {failures}"
            video_stats = _encode_subtitled_mp4(
                webm_path=video_path,
                mp4_path=args.video_out,
                cues=cues,
                total_wall_sec=total_wall_sec,
            )
        finally:
            if server_proc.poll() is None:
                server_proc.terminate()
                try:
                    server_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server_proc.kill()

    size_bytes = args.video_out.stat().st_size
    meta = {
        "video_path": str(args.video_out),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "page_errors": failures,
        "video": video_stats,
        "chapter_notes": chapter_notes,
        "subtitles": [{"time_sec": t, "text": txt} for t, txt in cues],
    }
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)
    args.meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Showcase demo saved -> {args.video_out} ({meta['size_mb']} MB, {video_stats})")


if __name__ == "__main__":
    main()
