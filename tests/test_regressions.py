"""Offline regression tests for pipeline state, GT validity and archive transactions."""
import io
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio import app as web
from studio import restoration as restoration
from studio.config import ModelMissingError
from studio.semantic_archive import SemanticArchive


@pytest.fixture
def client(tmp_path, monkeypatch, fake_embedder):
    monkeypatch.setattr(web, "_SESSIONS", {})
    monkeypatch.setattr(web, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(web, "ARCHIVE_DIR", tmp_path / "archive")
    monkeypatch.setattr(web, "_ARCHIVE", SemanticArchive(tmp_path / "archive", fake_embedder))
    monkeypatch.setattr(restoration, "_denoise_dncnn", lambda image: image.copy())
    monkeypatch.setattr(web, "estimate_depth", lambda image: np.tile(np.linspace(0, 1, image.shape[1]), (image.shape[0], 1)).astype(np.float32))
    return TestClient(web.app)


def test_restore_invalidates_depth_and_export(client):
    sid = client.post("/api/session/start", data={"sample_id": "cat_single"}).json()["session_id"]
    base = f"/api/session/{sid}"
    assert client.post(base + "/restore", json={}).status_code == 200
    assert client.post(base + "/depth", json={"source": "baseline"}).status_code == 200
    assert client.post(base + "/restore", json={}).status_code == 200
    assert client.post("/api/archive/add", json={"session_id": sid}).status_code == 422
    with zipfile.ZipFile(io.BytesIO(client.get(base + "/export").content)) as zf:
        assert not any(name.startswith("step3_") for name in zf.namelist())
    assert client.post(base + "/depth", json={"source": "deep"}).status_code == 200
    assert client.post("/api/archive/add", json={"session_id": sid}).status_code == 200


def test_session_limit_releases_old_images_and_keeps_archive(client, monkeypatch):
    monkeypatch.setattr(web, "MAX_SESSIONS", 2)
    def start():
        return client.post("/api/session/start", data={"sample_id": "cat_single"}).json()["session_id"]
    first, second = start(), start()
    first_dir = web._SESSIONS[first].session_dir
    assert not web._SESSIONS[first].alignment.visuals
    marker = web._ARCHIVE.archive_dir / "keep.txt"
    marker.write_text("archive")
    third = start()
    assert set(web._SESSIONS) == {second, third}
    assert not first_dir.exists()
    web._SESSIONS[second].last_used -= web.SESSION_TTL_SECONDS + 1
    start()
    assert second not in web._SESSIONS and third in web._SESSIONS
    assert marker.read_text() == "archive"


def test_blur_update_reuses_unchanged_images_and_export_has_params(client, monkeypatch):
    import json
    sid = client.post("/api/session/start", data={"sample_id": "cat_single"}).json()["session_id"]
    base = "/api/session/" + sid
    assert client.post(base + "/restore", json={"baseline_strength": 7, "synthetic_noise_sigma": 5}).is_success
    assert client.post(base + "/depth", json={}).is_success
    saved = []
    original = web.save_rgb_image
    def trace(image, path):
        saved.append(path.name)
        original(image, path)
    monkeypatch.setattr(web, "save_rgb_image", trace)
    assert client.post(base + "/depth", json={"blur_strength": 23}).is_success
    assert saved == ["step3_depth_effect.png"]
    with zipfile.ZipFile(io.BytesIO(client.get(base + "/export").content)) as zf:
        report = json.loads(zf.read("report.json"))
        assert report["step2_restoration"]["synthetic_noise_sigma"] == 5
        assert report["step2_restoration"]["baseline_strength"] == 7
        assert report["step1_alignment"]["params"]["ratio_thresh"] == .75


def test_gt_rejects_unrelated_and_preserves_black_pixels(monkeypatch):
    monkeypatch.setattr(restoration, "_denoise_dncnn", lambda image: image.copy())
    black = np.zeros((32, 32, 3), np.uint8)
    exact = restoration.restore_image(black, clean_gt=black)
    assert exact.metrics["degraded"] == {"psnr": 99.0, "ssim": 1.0}
    other = restoration.restore_image(black, clean_gt=np.full((48, 48, 3), 128, np.uint8))
    assert other.metrics is None and other.error_maps is None and other.clean_aligned is None


def test_equal_size_does_not_imply_valid_gt(monkeypatch, unrelated_views):
    import cv2
    monkeypatch.setattr(restoration, "_denoise_dncnn", lambda image: image.copy())
    image, other = unrelated_views
    wrong = cv2.resize(other, image.shape[1::-1])
    result = restoration.restore_image(image, clean_gt=wrong)
    assert result.metrics is None and result.error_maps is None


def test_second_filter_reuses_noisy_input_and_single_inference(monkeypatch):
    calls = []
    def count(image):
        calls.append(image)
        return image.copy()
    monkeypatch.setattr(restoration, "_denoise_dncnn", count)
    image = np.full((64, 64, 3), 128, np.uint8)
    result = restoration.restore_image(image, synthetic_noise_sigma=20)
    other, scores, _ = restoration.compare_baseline(result, "bilateral", 10)
    assert len(calls) == 1
    assert "σ = 20" in result.gt_alignment_note
    assert np.array_equal(result.clean_aligned, image)
    assert not np.array_equal(image, result.degraded_image)
    assert scores == restoration._compute_metrics(other, image, result.metric_mask)


def test_add_failure_preserves_disk_and_existing_id(tmp_path, fake_embedder, monkeypatch):
    archive = SemanticArchive(tmp_path / "archive", fake_embedder)
    image = np.full((32, 32, 3), 128, np.uint8)
    archive.add_item(image, image, "original", item_id="existing")
    before = {str(p.relative_to(archive.archive_dir)): p.read_bytes() for p in archive.archive_dir.rglob("*") if p.is_file()}
    def fail(_):
        raise ModelMissingError("offline")
    monkeypatch.setattr(fake_embedder, "encode_image", fail)
    for uid in ("new", "existing"):
        with pytest.raises(ModelMissingError):
            archive.add_item(image * 0, image, "changed", item_id=uid)
        after = {str(p.relative_to(archive.archive_dir)): p.read_bytes() for p in archive.archive_dir.rglob("*") if p.is_file()}
        assert before == after
        assert SemanticArchive(archive.archive_dir, fake_embedder).list_items()[0].title == "original"


def test_cold_restart_full_rankings_and_import_failure(tmp_path, fake_embedder, monkeypatch):
    archive = SemanticArchive(tmp_path / "archive", fake_embedder)
    for i in range(3):
        image = np.random.default_rng(i).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        archive.add_item(image, 255 - image, str(i), index_source="restored" if i % 2 else "depth_effect")
    queries = ["mèo", "an astronaut", "coffee"]
    def rankings(ar):
        return [[(h.item.item_id, h.cosine_similarity) for h in ar.search(q)] for q in queries]
    expected = rankings(archive)
    assert rankings(SemanticArchive(archive.archive_dir, fake_embedder)) == expected
    archive.index_path.unlink()
    cold = SemanticArchive(archive.archive_dir, fake_embedder)
    assert not cold.has_valid_index()
    assert cold.rebuild_index() == 3
    assert rankings(cold) == expected
    bundle = archive.export_zip(tmp_path / "bundle.zip")
    imported = SemanticArchive(tmp_path / "imported", fake_embedder)
    assert imported.import_zip(bundle) == 3
    assert rankings(imported) == expected
    before = {str(p.relative_to(imported.archive_dir)): p.read_bytes() for p in imported.archive_dir.rglob("*") if p.is_file()}
    def fail(_):
        raise ModelMissingError("offline")
    monkeypatch.setattr(fake_embedder, "encode_image", fail)
    with pytest.raises(ModelMissingError):
        imported.import_zip(bundle)
    assert before == {str(p.relative_to(imported.archive_dir)): p.read_bytes() for p in imported.archive_dir.rglob("*") if p.is_file()}


def test_roi_pixels_and_empty_archive(client):
    assert client.post("/api/archive/search", json={"query": "cat"}).json()["results"] == []
    assert client.get("/api/archive/export").json()["error"] == "empty_archive"
    sid = client.post("/api/session/start", data={"sample_id": "cat_single"}).json()["session_id"]
    base = f"/api/session/{sid}"
    assert client.post(base + "/restore", json={}).status_code == 200
    res = client.post(base + "/roi", json={"x": 80, "y": 80, "w": 120, "h": 120}).json()
    from studio.image_io import decode_image_bytes
    for name in ("degraded", "baseline", "deep"):
        crop = decode_image_bytes(client.get(res["crops"][name + "_crop"]).content)
        original = getattr(web._SESSIONS[sid], name + "_image")
        assert np.array_equal(crop, original[80:200, 80:200])


def test_seed_deduplicates_and_uses_pipeline(client):
    result = client.post("/api/archive/seed-samples").json()
    assert len(result["added_ids"]) == 4 and result["archive_count"] == 4
    assert client.post("/api/archive/seed-samples").json()["added_ids"] == []
    from studio.image_io import load_rgb_image
    for item in web._ARCHIVE.list_items():
        assert item.metadata["pipeline_version"] == 2
        if item.metadata["sample_id"] == "cat_single":
            restored = load_rgb_image(web._ARCHIVE.items_dir / item.item_id / "restored.png")
            noisy = load_rgb_image(web.SAMPLES_DIR / "cat_single/view_1.png")
            gt = load_rgb_image(web.SAMPLES_DIR / "cat_single/clean_gt.png")
            assert np.array_equal(restored, noisy)  # the DnCNN test double returns its input
            assert not np.array_equal(restored, gt)
            effect = load_rgb_image(web._ARCHIVE.items_dir / item.item_id / "depth_effect.png")
            params = dict(item.metadata["depth_params"])
            assert params.pop("source") == "deep"
            assert params["blur_strength"] == 16
            expected = web.apply_depth_effect(restored, web.estimate_depth(restored), **params)
            assert np.array_equal(effect, expected.effect_image)


def test_index_write_failure_rolls_back_replacement(tmp_path, fake_embedder, monkeypatch):
    archive = SemanticArchive(tmp_path / "archive", fake_embedder)
    image = np.full((32, 32, 3), 128, np.uint8)
    archive.add_item(image, image, "original", item_id="existing")
    before = {str(p.relative_to(archive.archive_dir)): p.read_bytes() for p in archive.archive_dir.rglob("*") if p.is_file()}
    def fail(*args, **kwargs):
        raise OSError("disk full simulated")
    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError):
        archive.add_item(image * 0, image, "changed", item_id="existing")
    assert before == {str(p.relative_to(archive.archive_dir)): p.read_bytes() for p in archive.archive_dir.rglob("*") if p.is_file()}
    assert archive.list_items()[0].title == "original"


def test_uploaded_gt_and_reference_clear_stale_files(client):
    from PIL import Image
    def png(image):
        out = io.BytesIO()
        Image.fromarray(image).save(out, format="PNG")
        return out.getvalue()
    image = np.zeros((32, 32, 3), np.uint8)
    start = client.post("/api/session/start", files=[("files", ("view.png", png(image), "image/png")), ("clean_gt", ("clean_gt.png", png(image), "image/png"))]).json()
    base = "/api/session/" + start["session_id"]
    response = client.post(base + "/restore", json={})
    assert response.status_code == 200
    assert response.json()["metrics"]["degraded"]["psnr"] == 99
    assert response.json()["error_maps"]["deep_err"]
    assert client.post(base + "/depth", json={}).status_code == 200
    assert client.post(base + "/use-reference").status_code == 200
    assert client.post("/api/archive/add", json={"session_id": start["session_id"]}).status_code == 422
    with zipfile.ZipFile(io.BytesIO(client.get(base + "/export").content)) as zf:
        assert not any(name.startswith(("step2_", "step3_")) for name in zf.namelist())
