"""Tests for Step 3 subject segmentation (IS-Net & MobileSAM ONNX)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from studio import app as web
from studio import subjects
from studio.config import InputValidationError, ModelMissingError
from studio.depth_effects import apply_depth_effect
from studio.image_io import load_rgb_image
from studio.semantic_archive import SemanticArchive


class _FakeEmbedder:
    def encode_image(self, image: np.ndarray) -> np.ndarray:
        vec = np.ones(16, dtype=np.float32)
        return vec / np.linalg.norm(vec)

    def encode_text(self, text: str) -> np.ndarray:
        vec = np.ones(16, dtype=np.float32)
        return vec / np.linalg.norm(vec)


@pytest.fixture
def subject_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    sessions_dir = tmp_path / "sessions"
    archive_dir = tmp_path / "archive"
    sessions_dir.mkdir()
    archive_dir.mkdir()
    monkeypatch.setattr(web, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(web, "_SESSIONS", {})
    monkeypatch.setattr(web, "_ARCHIVE", SemanticArchive(archive_dir, _FakeEmbedder()))
    monkeypatch.setattr(
        web,
        "restore_image",
        lambda img, **kwargs: type(
            "FakeRes",
            (),
            {
                "degraded_image": img.copy(),
                "baseline_image": img.copy(),
                "deep_image": img.copy(),
                "clean_aligned": None,
                "roi": (0, 0, min(64, img.shape[1]), min(64, img.shape[0])),
                "crops": {
                    "degraded_crop": img[:32, :32].copy(),
                    "baseline_crop": img[:32, :32].copy(),
                    "deep_crop": img[:32, :32].copy(),
                },
                "error_maps": None,
                "metrics": None,
                "gt_alignment_note": "",
                "baseline_method": "nlm",
            },
        )(),
    )
    return TestClient(web.app)


def test_validate_points_rules() -> None:
    valid = subjects.validate_points([[0.5, 0.5, 1], [0.1, 0.2, 0]])
    assert valid == [[0.5, 0.5, 1], [0.1, 0.2, 0]]

    for bad in (
        [],
        [[0.5, 0.5, 1]] * 17,
        [[0.5, 0.5, 0]],
        [[-0.1, 0.5, 1]],
        [[1.2, 0.5, 1]],
        [[0.5, float("nan"), 1]],
        [[True, 0.5, 1]],
        [[0.5, 0.5, True]],
        [[0.5, 0.5, 2]],
        [[0.5, 0.5]],
        "not-a-list",
    ):
        with pytest.raises(InputValidationError):
            subjects.validate_points(bad)


def test_missing_and_corrupt_subject_weights_fail_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"not-a-valid-onnx-model")
    missing = tmp_path / "missing.onnx"

    monkeypatch.setattr(
        subjects,
        "SUBJECT_MODELS",
        {
            "isnet": {"path": corrupt, "url": "http://invalid", "sha256": "0" * 64},
            "sam_encoder": {"path": missing, "url": "http://invalid", "sha256": "1" * 64},
            "sam_decoder": {"path": missing, "url": "http://invalid", "sha256": "2" * 64},
        },
    )
    subjects.clear_session_cache()

    assert subjects.is_isnet_available() is False
    assert subjects.is_mobilesam_available() is False

    dummy = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ModelMissingError) as exc_info:
        subjects.salient(dummy)
    assert exc_info.value.status_code == 503

    with pytest.raises(ModelMissingError) as exc_info2:
        subjects.encode(dummy)
    assert exc_info2.value.status_code == 503
    subjects.clear_session_cache()


def test_apply_depth_effect_with_subject_mask_preserves_subject_and_depth_falloff() -> None:
    # Textured background so blur differences between near and far planes are clearly measurable
    rng = np.random.default_rng(17)
    base_tex = rng.integers(20, 100, size=(160, 240, 3), dtype=np.uint8)
    img = base_tex.copy()
    # Keep red channel low on background to verify no red halo bleeds from subject
    img[..., 0] = rng.integers(0, 12, size=(160, 240), dtype=np.uint8)
    # Bright red midground subject (depth=0.40)
    img[45:115, 85:155] = (255, 0, 0)

    depth = np.zeros((160, 240), dtype=np.float32)
    depth[:, :120] = 0.85  # near background plane
    depth[:, 120:] = 0.10  # far background plane
    depth[45:115, 85:155] = 0.40  # midground subject

    mask = np.zeros((160, 240), dtype=np.float32)
    mask[45:115, 85:155] = 1.0

    res = apply_depth_effect(
        img,
        depth,
        blur_strength=24.0,
        feather_width=0.04,
        invert_focus=False,
        bg_desaturate=0.0,
        subject_mask=mask,
    )
    fg_core = res.soft_mask > 0.98
    assert np.any(fg_core)
    assert float(np.mean(np.abs(res.effect_image[fg_core].astype(np.float32) - img[fg_core].astype(np.float32)))) < 2.0

    # No red bleeding from subject into background outside mask
    fg_box = (mask > 0.5).astype(np.uint8) * 255
    near_ring = cv2.dilate(fg_box, np.ones((21, 21), np.uint8)) > 0
    bg_near = near_ring & (res.soft_mask < 0.01)
    assert np.any(bg_near)
    assert float(res.effect_image[..., 0][bg_near].max()) < 20.0

    # Far background (right strip) must be blurred more strongly than near background (left strip)
    near_strip = slice(0, 50)
    far_strip = slice(190, 240)
    near_diff = float(np.mean(np.abs(res.effect_image[:, near_strip].astype(np.float32) - img[:, near_strip].astype(np.float32))))
    far_diff = float(np.mean(np.abs(res.effect_image[:, far_strip].astype(np.float32) - img[:, far_strip].astype(np.float32))))
    assert far_diff > near_diff

    # Inverting focus flips sharp/blurred regions
    inv = apply_depth_effect(
        img,
        depth,
        blur_strength=24.0,
        feather_width=0.04,
        invert_focus=True,
        bg_desaturate=0.0,
        subject_mask=mask,
    )
    assert float(inv.soft_mask[80, 120]) < 0.05
    assert float(inv.soft_mask[10, 10]) > 0.95


def test_api_depth_subject_validation_caching_and_fallback(
    subject_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"depth": 0, "salient": 0, "encode": 0, "segment": 0}
    salient_mode = {"empty": False}

    def fake_depth(img: np.ndarray) -> np.ndarray:
        calls["depth"] += 1
        return np.tile(np.linspace(0.0, 1.0, img.shape[1], dtype=np.float32), (img.shape[0], 1))

    def fake_salient(img: np.ndarray) -> np.ndarray:
        calls["salient"] += 1
        m = np.zeros(img.shape[:2], dtype=np.float32)
        if not salient_mode["empty"]:
            h, w = img.shape[:2]
            m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
        return m

    def fake_encode(img: np.ndarray) -> np.ndarray:
        calls["encode"] += 1
        return np.zeros((1, 256, 64, 64), dtype=np.float32)

    def fake_segment(emb: np.ndarray, shape: tuple[int, ...], points: list[list[float]]) -> np.ndarray:
        calls["segment"] += 1
        m = np.zeros(shape[:2], dtype=np.float32)
        px, py = int(points[0][0] * shape[1]), int(points[0][1] * shape[0])
        cv2.circle(m, (px, py), 40, 1.0, -1)
        return m

    monkeypatch.setattr(web, "estimate_depth", fake_depth)
    monkeypatch.setattr(subjects, "salient", fake_salient)
    monkeypatch.setattr(subjects, "encode", fake_encode)
    monkeypatch.setattr(subjects, "segment", fake_segment)

    sid = subject_client.post("/api/session/start", data={"sample_id": "cat_single"}).json()["session_id"]
    base = f"/api/session/{sid}"
    assert subject_client.post(base + "/restore", json={}).status_code == 200

    # Validation happens BEFORE depth or subject inference
    assert subject_client.post(base + "/depth", json={"subject_mode": "bogus"}).status_code == 422
    assert subject_client.post(base + "/depth", json={"subject_mode": "points", "subject_points": []}).status_code == 422
    assert calls["depth"] == 0

    # Auto mode caches salient mask across blur adjustments
    r1 = subject_client.post(base + "/depth", json={"subject_mode": "auto", "blur_strength": 10}).json()
    r2 = subject_client.post(base + "/depth", json={"subject_mode": "auto", "blur_strength": 24}).json()
    assert r1["effective_subject_mode"] == "auto"
    assert r2["effective_subject_mode"] == "auto"
    assert calls["salient"] == 1
    assert calls["depth"] == 1

    # Points mode caches SAM encoder embedding across point refinements
    p1 = subject_client.post(
        base + "/depth", json={"subject_mode": "points", "subject_points": [[0.5, 0.5, 1]]}
    ).json()
    p2 = subject_client.post(
        base + "/depth",
        json={"subject_mode": "points", "subject_points": [[0.5, 0.5, 1], [0.1, 0.1, 0]]},
    ).json()
    assert p1["effective_subject_mode"] == "points"
    assert p2["effective_subject_mode"] == "points"
    assert calls["encode"] == 1
    assert calls["segment"] == 2

    # Re-running Step 2 invalidates cached salient masks and SAM embeddings
    salient_mode["empty"] = True
    assert subject_client.post(base + "/restore", json={}).status_code == 200
    fb = subject_client.post(base + "/depth", json={"subject_mode": "auto"}).json()
    assert fb["effective_subject_mode"] == "fallback"
    assert calls["salient"] == 2
    assert calls["depth"] == 2


def test_real_isnet_and_mobilesam_inference_on_sample(samples_dir: Path) -> None:
    if not (subjects.is_isnet_available() and subjects.is_mobilesam_available()):
        pytest.skip("Optional IS-Net / MobileSAM ONNX weights not downloaded.")
    img = load_rgb_image(samples_dir / "astronaut_3view" / "clean_gt.png")

    sal = subjects.salient(img)
    assert sal.shape == img.shape[:2]
    assert sal.dtype == np.float32
    assert float(sal.min()) >= 0.0 and float(sal.max()) <= 1.0
    assert 0.05 < float(sal.mean()) < 0.90

    emb = subjects.encode(img)
    seg = subjects.segment(emb, img.shape, [[0.5, 0.5, 1]])
    assert seg.shape == img.shape[:2]
    assert seg.dtype == np.float32
    assert float(seg.min()) >= 0.0 and float(seg.max()) <= 1.0
    assert 0.05 < float(seg.mean()) < 0.90
