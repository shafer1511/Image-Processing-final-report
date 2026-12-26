"""Tiling, validation, and an offline integration check for the optional checkpoint."""
import numpy as np
import pytest
import torch

from studio import restormer
from studio.config import ModelMissingError


@pytest.mark.parametrize("shape", [(1, 1), (35, 91), (193, 347), (368, 248)])
def test_tiling_covers_edges_preserves_shape_and_order(shape):
    image = np.random.default_rng(7).integers(0, 256, size=(*shape, 3), dtype=np.uint8)
    original = image.copy()
    class Invert(torch.nn.Module):
        def forward(self, inputs):
            assert all(s % 8 == 0 and s <= 160 for s in inputs.shape[-2:])
            return 1.0 - inputs

    result = restormer._tiled(image, Invert(), "cpu")
    np.testing.assert_array_equal(result, 255 - original)
    np.testing.assert_array_equal(image, original)


def test_missing_and_corrupt_weights_fail_explicitly(tmp_path, monkeypatch):
    path = tmp_path / "test.pth"
    monkeypatch.setattr(restormer, "WEIGHTS", path)
    restormer._load.cache_clear()
    with pytest.raises(ModelMissingError, match="Chưa có"):
        restormer._load("cpu")
    path.write_bytes(b"invalid")
    with pytest.raises(ModelMissingError, match="không hợp lệ"):
        restormer._load("cpu")


@pytest.mark.skipif(not restormer.WEIGHTS.exists(), reason="Optional Restormer checkpoint not installed")
def test_real_checkpoint_on_new_odd_sized_input():
    rng = np.random.default_rng(27)
    im = np.clip(rng.normal(92, 7, (55, 179, 3)), 0, 255).astype(np.uint8)
    orig = im.copy()
    mask = np.ones(im.shape[:2], bool)
    mask[:, :4] = False
    try:
        output = restormer.denoise(im, mask)
        assert output.dtype == np.uint8 and output.shape == im.shape
        np.testing.assert_array_equal(output[~mask], im[~mask])
        np.testing.assert_array_equal(im, orig)
        assert 75 < output[mask].mean() < 110
        assert not np.array_equal(output[mask], im[mask])
    finally:
        restormer._load.cache_clear()
