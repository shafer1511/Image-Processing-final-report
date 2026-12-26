"""Browser regression tests for the 4-step Studio demo and Step 2/Step 4 UX."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_sync.sync_playwright
expect = playwright_sync.expect

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(PROJECT_ROOT / "models_cache" / "playwright"))


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def studio_server(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Start an isolated Uvicorn instance backed by a temporary runtime directory."""
    port = _find_free_port()
    runtime_dir = tmp_path_factory.mktemp("studio_frontend_runtime")
    log_path = runtime_dir / "uvicorn.log"
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["STUDIO_RUNTIME_DIR"] = str(runtime_dir)
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HOME"] = str(PROJECT_ROOT / "models_cache" / "huggingface")

    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "studio.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    try:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                log_text = log_path.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(
                    f"Uvicorn exited prematurely (code {proc.returncode}):\n{log_text}"
                )
            try:
                with urllib.request.urlopen(f"{base_url}/api/status", timeout=1.0) as resp:
                    if resp.status == 200:
                        break
            except OSError:
                time.sleep(0.25)
        else:
            log_file.flush()
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            raise TimeoutError(f"Timed out waiting for Uvicorn at {base_url}:\n{log_text}")

        yield base_url
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_file.close()


@pytest.fixture(scope="module")
def chromium_browser():
    """Launch headless Chromium once for the module."""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture()
def studio_page(chromium_browser, studio_server: str):
    """Provide an isolated browser context/page with JS pageerror tracking."""
    context = chromium_browser.new_context(viewport={"width": 1440, "height": 1000})
    page = context.new_page()
    page.set_default_timeout(180_000)
    page_errors: list[str] = []
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.goto(studio_server, wait_until="networkidle")
    try:
        yield page, page_errors
    finally:
        context.close()


def test_new_upload_resets_old_gt_and_noise_and_downloads_panorama(studio_page, tmp_path, desk_views):
    page, errors = studio_page
    page.locator('[data-sample-id="cat_single"]').click()
    page.locator("#tab-step-2").click()
    page.locator("#synthetic-sigma").press("ArrowRight")
    assert page.locator("#synthetic-sigma").input_value() == "5"
    page.locator("#tab-step-1").click()
    page.locator("#input-clean-gt").set_input_files(PROJECT_ROOT / "data/samples/cat_single/clean_gt.png")
    page.locator("#input-files").set_input_files(desk_views)
    expect(page.locator("#input-clean-gt")).to_have_value("")
    page.locator("#btn-run-step1").click()
    expect(page.locator("#download-panorama")).to_be_visible(timeout=30000)
    expect(page.locator("#step1-summary")).to_contain_text("Ghép ngang")
    with page.expect_download() as downloaded:
        page.locator("#download-panorama").click()
    target = tmp_path / "panorama.png"
    downloaded.value.save_as(target)
    from PIL import Image
    with Image.open(target) as png:
        assert png.width > 1150 and 460 <= png.height <= 540
    with page.expect_response("**/restore") as response:
        page.locator("#btn-goto-step2").click()
    assert response.value.request.post_data_json["synthetic_noise_sigma"] == 0
    assert response.value.json()["metrics"] is None
    expect(page.locator("#step2-results")).to_be_visible()
    page.locator("details:has(#restore-wipe) summary").click()
    page.locator("#wipe-position").press("Home")
    assert page.locator("#restore-wipe").evaluate("el => el.style.getPropertyValue('--split')") == "0%"
    assert not errors


def test_demo_resets_stale_depth_and_step2_controls(studio_page) -> None:
    """Clicking 1-click demo resets stale Step 1/2/3 controls and completes cleanly."""
    page, page_errors = studio_page

    # Dirty Step 1, Step 2, and Step 3 controls before launching the demo.
    page.evaluate(
        """() => {
          document.getElementById("detector-select").value = "orb";
          document.getElementById("ratio-input").value = "0.85";
          document.getElementById("ratio-val").textContent = "0.85";
          document.getElementById("ransac-input").value = "8.0";
          document.getElementById("ransac-val").textContent = "8.0";

          document.getElementById("baseline-method").value = "bilateral";
          document.getElementById("baseline-strength").value = "22";
          document.getElementById("baseline-strength-val").textContent = "22";
          document.getElementById("synthetic-sigma").value = "25";
          document.getElementById("synthetic-sigma-val").textContent = "25";
          document.getElementById("step2-forward-source").value = "baseline";

          document.getElementById("depth-blur").value = "34";
          document.getElementById("depth-blur-val").textContent = "34";
          document.getElementById("depth-thresh").value = "0.75";
          document.getElementById("depth-thresh-val").textContent = "0.75";
          document.getElementById("depth-feather").value = "0.32";
          document.getElementById("depth-feather-val").textContent = "0.32";
          document.getElementById("depth-desat").value = "50";
          document.getElementById("depth-desat-val").textContent = "50%";
          document.getElementById("depth-invert").checked = true;
        }"""
    )

    restore_payloads: list[dict] = []
    start_bodies: list[str] = []

    def _capture_request(req) -> None:
        if req.method != "POST":
            return
        if req.url.endswith("/api/session/start"):
            start_bodies.append(req.post_data or "")
        elif req.url.endswith("/restore"):
            restore_payloads.append(req.post_data_json)

    page.on("request", _capture_request)

    page.locator("#btn-demo-astronaut").click()
    expect(page.locator("#demo-progress")).to_contain_text("Đã lưu cảnh", timeout=180_000)
    expect(page.locator("#loading-overlay")).to_be_hidden()
    expect(page.locator("#btn-demo-astronaut")).to_be_enabled()

    # Verify Step 1 FormData explicitly included reset detector/ratio/ransac.
    assert start_bodies, "Expected POST /api/session/start request"
    assert 'name="detector"' in start_bodies[-1] and "sift" in start_bodies[-1]
    assert 'name="ratio_thresh"' in start_bodies[-1] and "0.75" in start_bodies[-1]
    assert 'name="ransac_thresh"' in start_bodies[-1]

    # Verify Step 2 restore request used reset defaults rather than stale values.
    assert restore_payloads, "Expected POST /restore request"
    assert restore_payloads[-1]["baseline_method"] == "nlm"
    assert restore_payloads[-1]["baseline_strength"] == 10
    assert restore_payloads[-1]["synthetic_noise_sigma"] == 0

    # Verify Step 3 state & DOM display labels were reset to deterministic defaults.
    step3_params = page.evaluate("state.step3 && state.step3.params")
    assert step3_params is not None
    assert step3_params["blur_strength"] == 16
    assert step3_params["invert_focus"] is False
    assert step3_params["focus_threshold"] == 0.5
    assert step3_params["feather_width"] == pytest.approx(0.18)
    assert step3_params["bg_desaturate"] == pytest.approx(0.15)
    assert page.evaluate("state.step3.source") == "deep"

    expect(page.locator("#depth-blur-val")).to_have_text("16")
    expect(page.locator("#depth-thresh-val")).to_have_text("0.50")
    expect(page.locator("#depth-feather-val")).to_have_text("0.18")
    expect(page.locator("#depth-desat-val")).to_have_text("15%")
    expect(page.locator("#depth-invert")).not_to_be_checked()
    expect(page.locator("#baseline-strength-val")).to_have_text("10")
    expect(page.locator("#synthetic-sigma-val")).to_have_text("0")
    expect(page.locator("#ratio-val")).to_have_text("0.75")
    expect(page.locator("#ransac-val")).to_have_text("4.0")
    expect(page.locator("#search-results-wrap .hit-card").first).to_be_visible()

    assert page_errors == []


def test_demo_reports_failure_when_search_fails(studio_page) -> None:
    """When Step 4 search fails (HTTP 503), demo reports failure instead of success."""
    page, page_errors = studio_page

    def _fail_search(route) -> None:
        route.fulfill(
            status=503,
            content_type="application/json",
            body=json.dumps(
                {
                    "error": "siglip_model_missing",
                    "message": "Thiếu SigLIP",
                    "hint": "Chạy python scripts/download_models.py",
                }
            ),
        )

    page.route("**/api/archive/search", _fail_search)
    try:
        with page.expect_response(
            lambda r: r.url.endswith("/api/archive/search") and r.status == 503,
            timeout=180_000,
        ):
            page.locator("#btn-demo-astronaut").click()

        expect(page.locator("#loading-overlay")).to_be_hidden()
        expect(page.locator("#btn-demo-astronaut")).to_be_enabled()

        demo_text = page.locator("#demo-progress").text_content() or ""
        assert "Demo dừng" in demo_text, f"Unexpected #demo-progress text: {demo_text!r}"
        assert "Xem thứ hạng" not in demo_text, f"False success in #demo-progress: {demo_text!r}"

        expect(page.locator("#alert-box")).to_be_visible()
        expect(page.locator("#alert-hint")).to_contain_text("download_models.py")

        # Also verify manual search click does not produce an unhandled rejection.
        page.locator("#search-query").fill("phi hành gia")
        with page.expect_response(
            lambda r: r.url.endswith("/api/archive/search") and r.status == 503
        ):
            page.locator("#btn-search").click()
        expect(page.locator("#loading-overlay")).to_be_hidden()
        expect(page.locator("#alert-box")).to_be_visible()
        expect(page.locator("#alert-hint")).to_contain_text("download_models.py")
    finally:
        page.unroute("**/api/archive/search", _fail_search)

    assert page_errors == []


def test_step2_no_gt_shows_clear_real_photo_note(studio_page) -> None:
    """Uploading a real single photo without clean_gt hides metrics and explains no-GT mode."""
    page, page_errors = studio_page
    sample_img = PROJECT_ROOT / "data" / "samples" / "cat_single" / "view_1.png"
    assert sample_img.exists()

    page.locator("#input-files").set_input_files(str(sample_img))
    with page.expect_response(
        lambda r: r.url.endswith("/api/session/start") and r.status == 200
    ):
        page.locator("#btn-run-step1").click()
    expect(page.locator("#loading-overlay")).to_be_hidden()
    expect(page.locator("#step1-badge")).to_have_text("ẢNH ĐƠN")

    # Run Step 2 with synthetic_sigma = 0 and no clean_gt.
    assert page.locator("#synthetic-sigma").input_value() == "0"
    with page.expect_response(
        lambda r: r.url.endswith("/restore") and r.status == 200
    ):
        page.locator("#btn-goto-step2").click()
    expect(page.locator("#loading-overlay")).to_be_hidden()

    expect(page.locator("#step2-results")).to_be_visible()
    expect(page.locator("#step2-metrics-wrap")).to_be_hidden()
    expect(page.locator("#step2-gt-card")).to_be_visible()
    expect(page.locator("#gt-alignment-note")).to_be_visible()
    note_text = (page.locator("#gt-alignment-note").text_content() or "").strip()
    assert len(note_text) > 15
    assert "ảnh sạch" in note_text.lower() or "ground truth" in note_text.lower()

    # Also verify frontend fallback when backend omits gt_alignment_note with metrics=None.
    def _strip_gt_note(route) -> None:
        upstream = route.fetch()
        payload = upstream.json()
        payload["metrics"] = None
        payload["error_maps"] = None
        payload["gt_alignment_note"] = ""
        route.fulfill(
            status=upstream.status,
            content_type="application/json",
            body=json.dumps(payload),
        )

    page.route("**/api/session/*/restore", _strip_gt_note)
    try:
        with page.expect_response(
            lambda r: r.url.endswith("/restore") and r.status == 200
        ):
            page.locator("#btn-run-step2").click()
        expect(page.locator("#loading-overlay")).to_be_hidden()
        expect(page.locator("#step2-metrics-wrap")).to_be_hidden()
        expect(page.locator("#gt-alignment-note")).to_contain_text(
            "Chế độ ảnh thực tế không kèm ảnh sạch đối chiếu (Ground Truth)"
        )
    finally:
        page.unroute("**/api/session/*/restore", _strip_gt_note)

    assert page_errors == []


def test_photo_upload_comparison_and_stale_controls(studio_page):
    page, errors = studio_page
    road = PROJECT_ROOT / "data/real_photos/lowlight_1view/red_light_wet_road.png"
    page.locator("#input-files").set_input_files(road)
    page.locator("#btn-run-step1").click()
    page.locator("#btn-goto-step2").click()
    expect(page.locator("#step2-results")).to_be_visible(timeout=120_000)
    expect(page.locator("#step2-forward-source")).to_have_value("photo")
    expect(page.locator("#photo-info")).to_contain_text("65/100")
    expect(page.locator("#step2-metrics-wrap")).to_be_hidden()
    has_flare = (PROJECT_ROOT / "models_cache/flare7kpp.pth").exists()
    if has_flare:
        expect(page.locator("#glare-mode")).to_have_value("auto")
        expect(page.locator("#glare-result")).to_contain_text("Đã áp dụng bộ lọc")
    page.locator("details:has(#restore-wipe) summary").click()
    if has_flare:
        expect(page.locator("#wipe-left")).to_have_value("before_glare")
        page.locator("#wipe-zoom").select_option("2")
        assert "before_glare_crop" in page.locator("#wipe-input").get_attribute("src")
        page.locator("#wipe-zoom").select_option("0")
    right = page.locator("#wipe-deep")
    assert "step2_photo.png" in right.get_attribute("src")
    page.locator("#wipe-source").select_option("deep")
    assert "step2_deep.png" in right.get_attribute("src")
    page.locator("#wipe-zoom").select_option("4")
    with page.expect_response("**/roi"):
        page.locator("#img-s2-degraded").click(position={"x": 15, "y": 25})
    expect(page.locator("#roi-coords-label")).to_contain_text("x=0,")
    assert "deep_crop.png" in right.get_attribute("src")
    with page.expect_download() as download:
        page.locator("#download-photo").click()
    assert download.value.path().stat().st_size > 1000
    page.locator("#photo-mode").select_option("denoise")
    expect(page.locator("#glare-mode")).to_be_disabled()
    expect(page.locator("#shadow-lift")).to_be_disabled()
    expect(page.locator("#restore-stale")).to_be_visible()
    expect(page.locator("#tab-step-3")).to_be_disabled()
    expect(page.locator("#step2-results")).to_be_hidden()
    page.locator("#btn-run-step2").click()
    expect(page.locator("#photo-info")).to_contain_text("Giữ độ sáng gốc")
    expect(page.locator("#restore-stale")).to_be_hidden()
    expect(page.locator("#roi-coords-label")).to_contain_text("x=0,")
    expect(page.locator("#tab-step-3")).to_be_enabled()
    assert not errors


@pytest.mark.skipif(not (PROJECT_ROOT / "models_cache/real_denoising.pth").exists(),
                    reason="Optional Restormer checkpoint not installed")
def test_restormer_from_arbitrary_upload(studio_page, tmp_path):
    from studio.image_io import load_rgb_image, save_rgb_image

    page, errors = studio_page
    img = load_rgb_image(PROJECT_ROOT / "data/real_photos/lowlight_1view/red_light_wet_road.png")
    upload = save_rgb_image(img[-172:-36, 124:335], tmp_path / "arbitrary-upload.png")
    page.locator("#input-files").set_input_files(upload)
    page.locator("#btn-run-step1").click()
    expect(page.locator("#btn-goto-step2")).to_be_visible()
    page.locator("#tab-step-2").click()
    page.locator("#use-restormer").check()
    page.locator("#photo-mode").select_option("denoise")
    page.locator("#btn-run-step2").click()
    expect(page.locator("#restormer-card")).to_be_visible(timeout=90_000)
    expect(page.locator("#wipe-source")).to_have_value("restormer")
    expect(page.locator("#download-raw")).to_be_hidden()
    with page.expect_download() as download:
        page.locator("#download-restormer").click()
    assert download.value.path().read_bytes() != upload.read_bytes()
    page.locator("#photo-mode").select_option("night")
    page.locator("#btn-run-step2").click()
    expect(page.locator("#download-raw")).to_be_visible()
    expect(page.locator("#restormer-title")).to_contain_text("nâng sáng")
    with page.expect_response("**/roi") as roi:
        page.locator("#img-s2-degraded").click()
    assert "restormer_crop" in roi.value.json()["crops"]
    page.locator("#use-restormer").uncheck()
    expect(page.locator("#restore-stale")).to_be_visible()
    expect(page.locator("#step2-forward-source option[value=restormer]")).to_be_disabled()
    assert not errors
