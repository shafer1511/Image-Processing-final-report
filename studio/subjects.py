"""Optional Step 3 subject segmentation via IS-Net and MobileSAM (ONNX Runtime)."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from studio.config import InputValidationError, MODELS_CACHE_DIR, ModelMissingError

SUBJECT_MODELS: dict[str, dict[str, Any]] = {
    "isnet": {
        "path": MODELS_CACHE_DIR / "isnet_general_use.onnx",
        "url": "https://huggingface.co/x-Liola-x/isnet-general-use-onnx/resolve/362ef325895d0d088b979de093494da7e6f17047/isnet-general-use.onnx",
        "sha256": "4c56bbc21588459dda11efba5a4a8ee163969da109ae170fb1988c1c2ea4a90a",
    },
    "sam_encoder": {
        "path": MODELS_CACHE_DIR / "mobile_sam_encoder.onnx",
        "url": "https://huggingface.co/Acly/MobileSAM/resolve/0d3b403339b4674a82493d5e97964dd78089ddc8/mobile_sam_image_encoder.onnx",
        "sha256": "580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749",
    },
    "sam_decoder": {
        "path": MODELS_CACHE_DIR / "mobile_sam_decoder.onnx",
        "url": "https://huggingface.co/Acly/MobileSAM/resolve/0d3b403339b4674a82493d5e97964dd78089ddc8/sam_mask_decoder_multi.onnx",
        "sha256": "8976b90a87ba50a6a72217a5ff994f7d25ce16f2229fcc1ed259e1294c622ffe",
    },
}

_DIGEST_CACHE: dict[tuple[str, int, int], bool] = {}
_SESSION_CACHE: dict[str, Any] = {}


def has_onnxruntime() -> bool:
    """Return True when onnxruntime is installed without importing it eagerly."""
    return importlib.util.find_spec("onnxruntime") is not None


def verify_model_file(path: Path, expected_sha256: str) -> bool:
    """Verify ONNX file SHA-256 digest, cached by (path, mtime_ns, size)."""
    if not path.is_file():
        return False
    try:
        st = path.stat()
        key = (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
        if key in _DIGEST_CACHE:
            return _DIGEST_CACHE[key]
        with path.open("rb") as f:
            ok = hashlib.file_digest(f, "sha256").hexdigest() == expected_sha256
        _DIGEST_CACHE[key] = ok
        return ok
    except OSError:
        return False


def is_isnet_available() -> bool:
    spec = SUBJECT_MODELS["isnet"]
    return has_onnxruntime() and verify_model_file(spec["path"], spec["sha256"])


def is_mobilesam_available() -> bool:
    enc = SUBJECT_MODELS["sam_encoder"]
    dec = SUBJECT_MODELS["sam_decoder"]
    return (
        has_onnxruntime()
        and verify_model_file(enc["path"], enc["sha256"])
        and verify_model_file(dec["path"], dec["sha256"])
    )


def clear_session_cache() -> None:
    """Clear cached ONNX Runtime sessions and digest verifications."""
    _SESSION_CACHE.clear()
    _DIGEST_CACHE.clear()


def _get_session(key: str) -> Any:
    if key in _SESSION_CACHE:
        return _SESSION_CACHE[key]
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ModelMissingError(
            "Chưa cài thư viện onnxruntime cho mô hình tách chủ thể.",
            code="onnxruntime_missing",
            hint="Chạy lệnh: pip install onnxruntime",
        ) from exc

    spec = SUBJECT_MODELS[key]
    path: Path = spec["path"]
    if not verify_model_file(path, spec["sha256"]):
        raise ModelMissingError(
            f"Thiếu hoặc hỏng trọng số tách chủ thể '{path.name}'.",
            code="subject_model_missing",
            hint="Chạy lệnh: python -m scripts.download_models --subject rồi tải lại trang.",
        )

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    _SESSION_CACHE[key] = sess
    return sess


def salient(image: np.ndarray) -> np.ndarray:
    """Predict automatic foreground saliency mask [0.0, 1.0] from an RGB uint8 image."""
    h, w = image.shape[:2]
    x = cv2.resize(image, (640, 640), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0 - 0.5
    tensor = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    score = _get_session("isnet").run(["output"], {"input": tensor})[0][0, 0]
    return cv2.resize(score.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).clip(0.0, 1.0).astype(np.float32)


def encode(image: np.ndarray) -> np.ndarray:
    """Encode an RGB uint8 image into MobileSAM image embeddings."""
    h, w = image.shape[:2]
    scale = 1024.0 / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    rgb = np.ascontiguousarray(cv2.resize(image, size, interpolation=cv2.INTER_LINEAR).astype(np.float32))
    return _get_session("sam_encoder").run(None, {"input_image": rgb})[0]


def validate_points(points: Any) -> list[list[float]]:
    """Validate 1..16 normalized [x, y, label] prompts (label 1=keep, 0=omit)."""
    if not isinstance(points, list) or not 1 <= len(points) <= 16:
        raise InputValidationError(
            "Hãy chọn từ 1 đến 16 điểm trên ảnh để tách chủ thể.",
            code="invalid_subject_points",
        )
    normalized: list[list[float]] = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 3:
            raise InputValidationError(
                "Định dạng điểm chọn không hợp lệ (cần [x, y, label]).",
                code="invalid_subject_points",
            )
        x, y, label = p
        if (
            not isinstance(x, (int, float))
            or isinstance(x, bool)
            or not isinstance(y, (int, float))
            or isinstance(y, bool)
            or not np.isfinite(float(x))
            or not np.isfinite(float(y))
            or not (0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0)
            or isinstance(label, bool)
            or label not in (0, 1)
        ):
            raise InputValidationError(
                "Tọa độ điểm chọn phải nằm trong [0, 1] và nhãn phải là 0 (loại) hoặc 1 (giữ).",
                code="invalid_subject_points",
            )
        normalized.append([float(x), float(y), int(label)])
    if normalized[0][2] != 1:
        raise InputValidationError(
            "Hãy chọn ít nhất một điểm trên chủ thể (+ Giữ) trước khi thêm điểm loại nền.",
            code="invalid_subject_points",
        )
    return normalized


def segment(embedding: np.ndarray, shape: tuple[int, ...], points: list[list[float]]) -> np.ndarray:
    """Decode a MobileSAM soft probability mask [0.0, 1.0] guided by normalized point prompts."""
    pts = validate_points(points)
    h, w = int(shape[0]), int(shape[1])
    scale = 1024.0 / max(h, w)
    size = np.float32([round(w * scale), round(h * scale)])
    coords = np.float32([p[:2] for p in pts] + [[0.0, 0.0]]) * size
    labels = np.float32([[p[2] for p in pts] + [-1]])
    inputs = {
        "image_embeddings": embedding,
        "point_coords": coords[None],
        "point_labels": labels,
        "mask_input": np.zeros((1, 1, 256, 256), np.float32),
        "has_mask_input": np.zeros(1, np.float32),
        "orig_im_size": np.float32([h, w]),
    }
    masks, scores = _get_session("sam_decoder").run(["masks", "iou_predictions"], inputs)

    rank = scores[0].astype(np.float32).copy()
    for x, y, label in pts:
        px = min(w - 1, int(x * w))
        py = min(h - 1, int(y * h))
        inside = masks[0, :, py, px] > 0
        rank -= 2.0 * (inside != bool(label))
    area = (masks[0] > 0).mean(axis=(1, 2))
    rank[(area > 0.985) | (area < 0.0001)] -= 3.0
    best = int(np.argmax(rank))
    if float(rank[best]) < 0.0:
        raise InputValidationError(
            "Chưa tách được vùng chọn rõ ràng. Hãy thử bấm điểm khác bên trong chủ thể.",
            code="subject_selection_failed",
        )

    logits = masks[0, best]
    _, components = cv2.connectedComponents(np.uint8(logits > 0))
    keep = {
        int(components[min(h - 1, int(y * h)), min(w - 1, int(x * w))])
        for x, y, lbl in pts
        if lbl == 1
    }
    keep.discard(0)
    support = np.isin(components, list(keep))
    prob = 1.0 / (1.0 + np.exp(-np.clip(4.0 * logits, -20.0, 20.0)))
    return (support.astype(np.float32) * prob).clip(0.0, 1.0).astype(np.float32)
