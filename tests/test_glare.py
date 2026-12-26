import cv2
import numpy as np
import pytest

from studio import glare
from studio.config import ModelMissingError


def test_modes_skip_bright_scenes_and_reuse_cached_estimate(monkeypatch):
    image = np.full((129, 221, 3), 78, np.uint8)
    def unexpected(_):
        pytest.fail("Unnecessary inference")
    monkeypatch.setattr(glare, "estimate", unexpected)
    for mode, brightness in (("off", 21), ("auto", 150)):
        maps, info = glare.plan(image, mode=mode, median=brightness, halo=80, streak=95)
        assert maps is None and not info["halo"] and not info["streak"]
    m = np.ones((37, 37), np.float32)
    prior = glare.GlareEstimate(m, np.repeat(m[..., None], 3, 2), m, .10)
    _, weak = glare.plan(image, mode="auto", median=30, halo=80, streak=95, cached=prior)
    assert weak["status"] == "weak"
    cached, manual = glare.plan(image, mode="manual", median=150, halo=0, streak=42, cached=prior)
    assert cached is prior and manual["streak"] == 42 and manual["halo"] == 0


@pytest.mark.parametrize("angle", [0, 30, 90, 140])
def test_luminous_streak_detection_is_directional_and_keeps_invalid_pixels(angle):
    image = np.full((256, 256, 3), 32, np.uint8)
    step = np.rint(102 * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])).astype(int)
    cv2.line(image, tuple(128 - step), tuple(128 + step), (150, 200, 240), 3)
    rgb = image.astype(np.float32) / 255
    maps = glare.estimate_maps(rgb, rgb, np.zeros_like(rgb))
    original = image.copy()
    mask = np.ones(image.shape[:2], np.uint8) * 255
    mask[:115, :] = 0
    out = glare.apply_glare(image, maps, 0, 95, mask)
    assert out[128, 128].mean() < image[128, 128].mean() * .8
    assert np.array_equal(out[:115], original[:115])
    assert np.array_equal(out[-8:], original[-8:])
    assert np.array_equal(image, original)
    assert np.array_equal(glare.apply_glare(image, maps, 0, 0), original)


def test_unavailable_weights_and_invalid_weights(tmp_path, monkeypatch):
    path = tmp_path / "absent.pth"
    monkeypatch.setattr(glare, "WEIGHTS", path)
    glare._load.cache_clear()
    with pytest.raises(ModelMissingError, match="Thiếu trọng số"):
        glare._load("cpu")
    path.write_bytes(b"corrupt")
    with pytest.raises(ModelMissingError, match="Không nạp"):
        glare._load("cpu")


def test_preserve_compact_lamp_on_top_of_streak():
    rgb = np.full((256, 256, 3), 30, np.uint8)
    cv2.line(rgb, (10, 100), (230, 100), (160, 180, 240), 2)
    cv2.circle(rgb, (91, 100), 6, (255, 255, 255), -1)
    image = rgb.astype(np.float32) / 255
    maps = glare.estimate_maps(image, image, np.zeros_like(image))
    output = glare.apply_glare(rgb, maps, 80, 95)
    assert output[100, 91].min() > 245
    assert output[100, 162].mean() < rgb[100, 162].mean() * .8


@pytest.mark.parametrize("brightness", [40, 88, 92, 115, 175])
def test_local_glare_independent_of_overall_exposure(monkeypatch, brightness):
    # Same local glare evidence across both sides of the former median cutoff.
    image = np.full((153, 287, 3), brightness, np.uint8)
    cv2.line(image, (91, 12), (146, 130), (255, 240, 201), 4)
    plane = np.ones((28, 28), np.float32)
    evidence = glare.GlareEstimate(plane, np.zeros((28, 28, 3), np.float32), plane, .62)
    monkeypatch.setattr(glare, "estimate", lambda im: evidence)
    _, info = glare.plan(image, mode="auto", median=brightness, halo=80, streak=95)
    assert info["status"] == "applied"
    assert (info["halo"], info["streak"]) == (80, 95)


@pytest.mark.parametrize("angle", [7, 33, 68, 90, 119, 156])
def test_white_rays_do_not_get_protected_as_single_lamps(angle):
    # A long, near-white ray and an isolated saturated lamp in a different place.
    im = np.full((280, 360, 3), 93, np.uint8)
    center = np.array([192, 146])
    delta = np.rint(100 * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])).astype(int)
    cv2.line(im, tuple(center - delta), tuple(center + delta), (255, 251, 241), 6)
    cv2.circle(im, (31, 47), 8, (255, 255, 255), -1)
    rgb = im.astype(np.float32) / 255
    maps = glare.estimate_maps(rgb, rgb, np.zeros_like(rgb))
    corrected = glare.apply_glare(im, maps, halo=0, streak=95)
    assert corrected[146, 192].mean() < 180
    assert corrected[47, 31].min() > 245
    assert np.array_equal(im[:20], corrected[:20])


@pytest.mark.parametrize("shape", [(81, 280), (327, 149), (270, 271), (17, 1200)])
def test_predicted_layers_preserve_aspect_and_remove_padding(monkeypatch, shape):
    import torch

    def identity(batch):
        assert all(edge % 128 == 0 for edge in batch.shape[-2:])
        return torch.cat([batch, torch.zeros_like(batch)], dim=1)

    monkeypatch.setattr(glare, "_load", lambda device: identity)
    pixels = np.random.default_rng(7).integers(0, 256, (*shape, 3), dtype=np.uint8)
    original, clean, flare = glare._predict(pixels, "cpu")
    assert original.shape[:2] == tuple(round(dim * 512 / max(shape)) for dim in shape)
    assert np.array_equal(original, clean)
    assert not flare.any()


def test_signed_colour_residual_and_isolated_reflection_are_local():
    pixels = np.full((124, 184, 3), 46, np.uint8)
    spot = np.zeros(pixels.shape[:2], np.uint8)
    cv2.circle(spot, (68, 85), 12, 1, -1)
    affected = spot.astype(bool)
    clean = pixels.astype(np.float32) / 255
    pixels[affected] = (41, 110, 202)
    rgb = pixels.astype(np.float32) / 255
    flare = np.zeros_like(rgb)
    flare[affected] = (.01, .35, .72)
    flare[7:31, 139:170] = .8
    maps = glare.estimate_maps(rgb, clean, flare)
    result = glare.apply_glare(pixels, maps, 100, 100)
    assert result[85, 68].tolist() == [46, 46, 46]
    assert np.array_equal(result[~affected], pixels[~affected])
    assert np.array_equal(glare.apply_glare(pixels, maps, 0, 0), pixels)


def test_model_supported_streak_does_not_erase_unrelated_bright_line():
    clean = np.full((180, 260, 3), .19, np.float32)
    cv2.line(clean, (8, 45), (237, 45), (.98, .98, .98), 4)
    layer = np.zeros_like(clean)
    cv2.line(layer, (38, 100), (198, 152), (.48, .62, .74), 3)
    rgb = clean + layer
    maps = glare.estimate_maps(rgb, clean, layer)
    pixels = np.rint(rgb * 255).astype(np.uint8)
    out = glare.apply_glare(pixels, maps, 80, 95)
    assert np.array_equal(pixels[:72], out[:72])
    assert np.mean(out[layer > 0]) < .45 * np.mean(pixels[layer > 0])
