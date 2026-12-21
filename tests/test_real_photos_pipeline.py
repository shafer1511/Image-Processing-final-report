"""Automated tests for the drop-in real-photo 4-stage evaluation pipeline."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import evaluate_real_photos as erp
from studio.config import ARCHIVE_DIR, SAMPLES_DIR
from studio.image_io import load_rgb_image
from studio.semantic_archive import SemanticArchive
from tests.conftest import FakeEmbedder


def _fast_fake_dncnn(image: np.ndarray) -> np.ndarray:
    """Fast deterministic denoiser stub that transforms the degraded image (never uses GT)."""
    return cv2.GaussianBlur(image, (3, 3), sigmaX=0.8)


def _fast_fake_depth(image: np.ndarray) -> np.ndarray:
    """Fast deterministic radial foreground depth map in [0.0, 1.0]."""
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2.0, w / 2.0
    dist = np.sqrt(((yy - cy) / max(1.0, cy)) ** 2 + ((xx - cx) / max(1.0, cx)) ** 2)
    return np.clip(1.0 - 0.75 * dist, 0.0, 1.0).astype(np.float32)


def _snapshot_tree(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.fixture
def patched_fast_models(monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    """Keep real alignment, NLM/Bilateral/metrics, bokeh, and SemanticArchive while mocking heavy NN weights."""
    fake_emb = FakeEmbedder()
    monkeypatch.setattr("studio.restoration._denoise_dncnn", _fast_fake_dncnn)
    monkeypatch.setattr(erp, "estimate_depth", _fast_fake_depth)
    monkeypatch.setattr(erp, "SiglipEmbedder", lambda: fake_emb)
    return fake_emb


def test_empty_input_exits_cleanly_via_cli(tmp_path: Path) -> None:
    empty_in = tmp_path / "empty_real_photos"
    empty_in.mkdir()
    out_dir = tmp_path / "out"

    proc_check = subprocess.run(
        [sys.executable, "-m", "scripts.evaluate_real_photos", "--input", str(empty_in), "--check-empty"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_check.returncode == 0
    assert "Chưa tìm thấy bộ ảnh thực tế" in proc_check.stdout
    assert "desk_3view" in proc_check.stdout

    proc_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.evaluate_real_photos",
            "--input",
            str(empty_in),
            "--output",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_run.returncode == 0
    assert "desk_3view" in proc_run.stdout
    assert not (out_dir / "evaluation_summary.json").exists()


def test_real_photos_pipeline_multiview_single_rejected_and_gt_integrity(
    tmp_path: Path,
    patched_fast_models: FakeEmbedder,
) -> None:
    archive_before = _snapshot_tree(ARCHIVE_DIR)

    in_dir = tmp_path / "real_photos"
    out_dir = tmp_path / "real_out"

    # 1. Multi-view (2 views + clean_gt): copy from coffee_2view
    multi_dir = in_dir / "coffee_multi_2view"
    multi_dir.mkdir(parents=True)
    shutil.copy2(SAMPLES_DIR / "coffee_2view" / "view_1.png", multi_dir / "view_1.png")
    shutil.copy2(SAMPLES_DIR / "coffee_2view" / "view_2.png", multi_dir / "view_2.png")
    shutil.copy2(SAMPLES_DIR / "coffee_2view" / "clean_gt.png", multi_dir / "clean_gt.png")

    # 2. Multi-view (3 views, NO clean_gt): copy from astronaut_3view
    three_dir = in_dir / "astro_multi_3view"
    three_dir.mkdir(parents=True)
    for i in (1, 2, 3):
        shutil.copy2(SAMPLES_DIR / "astronaut_3view" / f"view_{i}.png", three_dir / f"view_{i}.png")

    # 3. Single view WITHOUT clean_gt -> metrics MUST be None
    single_no_gt_dir = in_dir / "cat_single_nogt"
    single_no_gt_dir.mkdir(parents=True)
    shutil.copy2(SAMPLES_DIR / "cat_single" / "view_1.png", single_no_gt_dir / "view_1.png")

    # 4. Single view WITH clean_gt -> verify restored.png is NEVER replaced by clean_gt
    single_with_gt_dir = in_dir / "rocket_single_with_gt"
    single_with_gt_dir.mkdir(parents=True)
    shutil.copy2(SAMPLES_DIR / "rocket_single" / "view_1.png", single_with_gt_dir / "view_1.png")
    shutil.copy2(SAMPLES_DIR / "rocket_single" / "clean_gt.png", single_with_gt_dir / "clean_gt.png")

    # 5. Different scenes -> MUST be rejected at Step 1 (no fallback by default)
    rejected_dir = in_dir / "unrelated_rejected"
    rejected_dir.mkdir(parents=True)
    shutil.copy2(SAMPLES_DIR / "error_different_scenes" / "view_1.png", rejected_dir / "view_1.png")
    shutil.copy2(SAMPLES_DIR / "error_different_scenes" / "view_2.png", rejected_dir / "view_2.png")

    manifest = {
        "version": "1.0",
        "scenes": [
            {
                "id": "coffee_multi_2view",
                "title": "Coffee 2-view",
                "views": ["coffee_multi_2view/view_1.png", "coffee_multi_2view/view_2.png"],
                "clean_gt": "coffee_multi_2view/clean_gt.png",
                "suggested_queries": ["tách cà phê espresso"],
            },
            {
                "id": "astro_multi_3view",
                "title": "Astronaut 3-view",
                "views": [
                    "astro_multi_3view/view_1.png",
                    "astro_multi_3view/view_2.png",
                    "astro_multi_3view/view_3.png",
                ],
                "clean_gt": None,
                "suggested_queries": ["portrait of an astronaut"],
            },
            {
                "id": "cat_single_nogt",
                "title": "Cat Single No GT",
                "views": ["cat_single_nogt/view_1.png"],
                "clean_gt": None,
                "suggested_queries": ["chú mèo lông cam"],
            },
            {
                "id": "rocket_single_with_gt",
                "title": "Rocket Single With GT",
                "views": ["rocket_single_with_gt/view_1.png"],
                "clean_gt": "rocket_single_with_gt/clean_gt.png",
                "suggested_queries": ["a rocket at night"],
            },
            {
                "id": "unrelated_rejected",
                "title": "Unrelated Scenes",
                "views": ["unrelated_rejected/view_1.png", "unrelated_rejected/view_2.png"],
                "clean_gt": None,
                "suggested_queries": [],
            },
        ],
    }
    (in_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Invoke via main() to exercise full CLI argument parsing
    rc = erp.main(["--input", str(in_dir), "--output", str(out_dir), "--baseline", "nlm"])
    assert rc == 0

    summary_path = out_dir / "evaluation_summary.json"
    summary_md_path = out_dir / "summary.md"
    zip_path = out_dir / "collection.zip"
    assert summary_path.is_file()
    assert summary_md_path.is_file()
    assert zip_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    by_id = {s["scene_id"]: s for s in summary["scenes"]}

    # Multi-view 2 and 3 views accepted
    assert by_id["coffee_multi_2view"]["step1_alignment"]["status"] == "accepted"
    assert by_id["astro_multi_3view"]["step1_alignment"]["status"] == "accepted"
    assert by_id["coffee_multi_2view"]["step2_restoration"]["metrics"] is not None
    assert set(by_id["coffee_multi_2view"]["step2_restoration"]["metrics"].keys()) == {
        "degraded",
        "bilateral",
        "nlm",
        "deep",
    }

    # Single view WITHOUT GT -> metrics MUST be None (never fabricated)
    assert by_id["cat_single_nogt"]["step1_alignment"]["status"] == "single_passthrough"
    assert by_id["cat_single_nogt"]["step2_restoration"]["metrics"] is None
    assert by_id["astro_multi_3view"]["step2_restoration"]["metrics"] is None

    # Rejected unrelated scenes -> cleanly stopped after Step 1
    assert by_id["unrelated_rejected"]["step1_alignment"]["status"] == "rejected"
    assert by_id["unrelated_rejected"]["step1_alignment"]["used_reference_fallback"] is False
    assert by_id["unrelated_rejected"]["step2_restoration"] is None
    assert by_id["unrelated_rejected"]["step3_depth"] is None
    assert by_id["unrelated_rejected"]["archived_item_id"] is None

    # STRICT INVARIANT: restored.png must NEVER be substituted by clean_gt
    rocket_gt = load_rgb_image(single_with_gt_dir / "clean_gt.png")
    rocket_restored = load_rgb_image(out_dir / "rocket_single_with_gt" / "step2_restored.png")
    rocket_deep = load_rgb_image(out_dir / "rocket_single_with_gt" / "step2_deep.png")
    assert np.array_equal(rocket_restored, rocket_deep)
    assert not np.array_equal(rocket_restored, rocket_gt)

    # Archive item restored.png inside collection.zip also matches deep output, NOT clean_gt
    rocket_item_id = by_id["rocket_single_with_gt"]["archived_item_id"]
    assert rocket_item_id is not None
    archived_rocket_restored = load_rgb_image(out_dir / "archive" / "items" / rocket_item_id / "restored.png")
    assert np.array_equal(archived_rocket_restored, rocket_deep)
    assert not np.array_equal(archived_rocket_restored, rocket_gt)

    # Verify collection.zip is valid, contains 4 archived scenes, and imports cleanly into an isolated archive
    assert summary["step4_archive"]["item_count"] == 4
    assert summary["step4_archive"]["queries_run"] == 4
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert "manifest.json" in zf.namelist()
    reimported = SemanticArchive(tmp_path / "reimported_archive", embedder=patched_fast_models)
    assert reimported.import_zip(zip_path) == 4

    # Verify global data/archive was NEVER touched
    assert _snapshot_tree(ARCHIVE_DIR) == archive_before


def test_autoscan_and_reference_fallback(
    tmp_path: Path,
    patched_fast_models: FakeEmbedder,
) -> None:
    in_dir = tmp_path / "autoscan_photos"
    out_dir = tmp_path / "autoscan_out"

    # Unrelated pair WITHOUT manifest.json (tests auto-scan + clean_gt.* ignore + fallback flag)
    scene_dir = in_dir / "mismatch_pair"
    scene_dir.mkdir(parents=True)
    shutil.copy2(SAMPLES_DIR / "error_different_scenes" / "view_1.png", scene_dir / "a.png")
    shutil.copy2(SAMPLES_DIR / "error_different_scenes" / "view_2.png", scene_dir / "b.png")

    # Single clean image with clean_gt.png ignored as view, tested with synthetic_sigma > 0
    clean_dir = in_dir / "single_clean"
    clean_dir.mkdir(parents=True)
    shutil.copy2(SAMPLES_DIR / "rocket_single" / "clean_gt.png", clean_dir / "photo_1.png")
    shutil.copy2(SAMPLES_DIR / "rocket_single" / "clean_gt.png", clean_dir / "clean_gt.png")

    summary = erp.evaluate_real_photos(
        input_dir=in_dir,
        output_dir=out_dir,
        synthetic_sigma=15.0,
        baseline="bilateral",
        allow_reference_fallback=True,
        embedder=patched_fast_models,
    )
    assert summary is not None
    by_id = {s["scene_id"]: s for s in summary["scenes"]}

    # clean_gt.png was NOT treated as a second view
    assert by_id["single_clean"]["num_views"] == 1
    assert by_id["single_clean"]["has_clean_gt"] is True
    assert by_id["single_clean"]["step2_restoration"]["metrics"] is not None

    # Rejected pair continued via reference fallback just like the Web UI
    assert by_id["mismatch_pair"]["step1_alignment"]["status"] == "rejected"
    assert by_id["mismatch_pair"]["step1_alignment"]["used_reference_fallback"] is True
    assert by_id["mismatch_pair"]["step2_restoration"] is not None
    assert by_id["mismatch_pair"]["step3_depth"] is not None
    assert by_id["mismatch_pair"]["archived_item_id"] is not None
    assert summary["step4_archive"]["item_count"] == 2
