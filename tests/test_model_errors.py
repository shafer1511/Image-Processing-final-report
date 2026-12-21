"""Model failures are simulated without altering the user's weights."""
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from studio import restoration, depth_effects, semantic_archive
from studio.config import ModelMissingError


def test_missing_and_corrupt_dncnn(tmp_path, monkeypatch):
    monkeypatch.setattr(restoration, "_DNCNN_CACHE", {})
    path = tmp_path / "weights.pth"
    monkeypatch.setattr(restoration, "DNCNN_WEIGHTS_PATH", path)
    with pytest.raises(ModelMissingError) as error:
        restoration._load_dncnn("cpu")
    assert error.value.code == "dncnn_missing"
    path.write_bytes(b"x" * 2600000)
    with pytest.raises(ModelMissingError) as error:
        restoration._load_dncnn("cpu")
    assert error.value.code == "dncnn_invalid"
    assert error.value.status_code == 503 and "download_models.py" in error.value.hint


@pytest.mark.parametrize("kind", ["depth", "siglip"])
def test_hf_loader_preserves_oom_and_reports_offline(kind, monkeypatch):
    import transformers
    monkeypatch.setattr(depth_effects, "_DEPTH_CACHE", {})
    monkeypatch.setattr(semantic_archive, "_SIGLIP_CACHE", {})
    auto = transformers.AutoImageProcessor if kind == "depth" else transformers.AutoProcessor
    loader = depth_effects._load_depth_model if kind == "depth" else semantic_archive.SiglipEmbedder()._load
    def offline(*args, **kwargs):
        raise OSError("offline")
    monkeypatch.setattr(auto, "from_pretrained", offline)
    with pytest.raises(ModelMissingError) as error:
        loader("cpu")
    assert error.value.status_code == 503
    assert error.value.code == ("depth_model_missing" if kind == "depth" else "siglip_model_missing")
    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("simulated")
    monkeypatch.setattr(auto, "from_pretrained", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        loader("cuda")


def test_dncnn_inference_retries_cpu_once(monkeypatch):
    calls = []
    def load(dev):
        calls.append(dev)
        if dev == "cuda":
            raise torch.cuda.OutOfMemoryError("simulated")
        return torch.nn.Identity()
    monkeypatch.setattr(restoration, "get_device", lambda: "cuda")
    monkeypatch.setattr(restoration, "_load_dncnn", load)
    out = restoration._denoise_dncnn(np.full((24, 24, 3), 127, np.uint8))
    assert out.shape == (24, 24, 3)
    assert calls == ["cuda", "cpu"]


@pytest.mark.parametrize("kind", ["depth", "siglip_image", "siglip_text"])
@pytest.mark.parametrize("stage", ["load", "inference"])
def test_hf_oom_retries_cpu_once(kind, stage, monkeypatch):
    from types import SimpleNamespace
    calls = []
    class Processor:
        def __call__(self, **kwargs):
            return {"pixel_values": torch.ones(1, 3, 8, 8)} if "text" not in kwargs else {"input_ids": torch.ones(1, 8, dtype=torch.long)}
    original_to = torch.Tensor.to
    def cpu_tensor_to(tensor, *args, **kwargs):
        if args and args[0] == "cuda":
            args = ("cpu", *args[1:])
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", cpu_tensor_to)
    class Model:
        def __init__(self, device):
            self.device = device
        def check(self):
            if self.device == "cuda" and stage == "inference":
                raise torch.cuda.OutOfMemoryError("simulated inference failure")
        def __call__(self, **kwargs):
            self.check()
            return SimpleNamespace(predicted_depth=torch.arange(64).reshape(1, 8, 8).float())
        def get_image_features(self, **kwargs):
            self.check()
            return torch.ones(1, 16)
        def get_text_features(self, **kwargs):
            self.check()
            return torch.ones(1, 16)
    def load(device):
        calls.append(device)
        if device == "cuda" and stage == "load":
            raise torch.cuda.OutOfMemoryError("simulated load failure")
        return Processor(), Model(device)
    module = depth_effects if kind == "depth" else semantic_archive
    monkeypatch.setattr(module, "get_device", lambda: "cuda")
    if kind == "depth":
        monkeypatch.setattr(module, "_load_depth_model", load)
        out = module.estimate_depth(np.zeros((24, 24, 3), np.uint8))
        assert out.shape == (24, 24)
    else:
        embedder = module.SiglipEmbedder()
        monkeypatch.setattr(embedder, "_load", load)
        out = embedder.encode_image(np.zeros((24, 24, 3), np.uint8)) if kind.endswith("image") else embedder.encode_text("cat")
        assert np.isfinite(out).all() and np.linalg.norm(out) == pytest.approx(1)
    assert calls == ["cuda", "cpu"]
