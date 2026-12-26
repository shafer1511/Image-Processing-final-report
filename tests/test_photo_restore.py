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
