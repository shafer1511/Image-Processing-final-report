import numpy as np

from studio.photo_restore import restore_photo


def test_real_denoise_preserves_step_and_reduces_flat_noise():
    ref = np.full((120, 200, 3), 35., dtype=float)
    ref[:, 100:] = 145
    noisy = np.clip(ref + np.random.default_rng(204).normal(0, 6, ref.shape), 0, 255).astype(np.uint8)
    filtered, info = restore_photo(noisy, mode="denoise")
    assert info["applied_shadows"] == 0
    assert filtered[:, :95].std() < noisy[:, :95].std() * .8
    assert filtered[:, 100].mean() - filtered[:, 99].mean() > 100
    assert np.array_equal(restore_photo(noisy, strength=0, shadows=0)[0], noisy)


def test_auto_brightens_shadows_preserving_lights_and_excluded_pixels():
    image = np.full((96, 96, 3), 35, dtype=np.uint8)
    image[:8] = [255, 45, 15]
    image[-8:] = 255
    mask = np.ones(image.shape[:2], np.uint8) * 255
    mask[:, :12] = 0
    out, info = restore_photo(image, strength=0, valid_pixels=mask)
    assert info["applied_shadows"] == 65
    assert out[50, 50, 1] > 50
    assert np.array_equal(out[:8], image[:8])
    assert np.array_equal(out[-8:], image[-8:])
    assert np.array_equal(out[:, :12], image[:, :12])
    image[:] = 150
    assert restore_photo(image)[1]["applied_shadows"] == 0
    assert restore_photo(image, mode="night")[0].mean() > 150


def test_two_scale_noise_estimate_handles_bilinear_warped_noise():
    import cv2

    clean = np.full((140, 220, 3), 60, dtype=np.uint8)
    clean[:, 110:] = 175
    rng = np.random.default_rng(123)
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0, 18.0, clean.shape), 0, 255).astype(np.uint8)
    h, w = noisy.shape[:2]
    shift = np.float32([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]])
    warped = cv2.warpAffine(noisy, shift, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    y_warped = cv2.cvtColor(warped.astype(np.float32), cv2.COLOR_RGB2YCrCb)[..., 0]
    kernel = np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]) / 6.0
    sigma_1x = float(np.median(np.abs(cv2.filter2D(y_warped, -1, kernel)))) / 0.67449

    filtered, info = restore_photo(warped, mode="denoise")
    _, clean_info = restore_photo(clean, mode="denoise")
    # RGB->Y scales sigma by ~0.67 and 0.5px bilinear shift by ~0.5 (true luma std ~6.0).
    assert info["estimated_sigma"] >= 5.0
    assert info["estimated_sigma"] > sigma_1x * 2.0
    assert filtered[:, :95].std() < warped[:, :95].std() * 0.75
    assert clean_info["estimated_sigma"] < 2.0
