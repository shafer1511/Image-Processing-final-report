"""FastAPI backend serving the 4-stage Computer Vision Studio API and Web UI."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from studio.alignment import AlignmentResult, align_and_stitch
from studio.config import (
    ARCHIVE_DIR,
    DEPTH_MODEL_ID,
    InputValidationError,
    MAX_UPLOAD_BYTES,
    PROJECT_ROOT,
    SAMPLES_DIR,
    SESSIONS_DIR,
    SIGLIP_MODEL_ID,
    STATIC_DIR,
    SUPPORTED_QUERY_LANGUAGES,
    StudioError,
    ensure_runtime_dirs,
    get_device_info,
)

SHOWCASE_ARCHIVE_ZIP = PROJECT_ROOT / "examples_output" / "real_photos" / "showcase_collection.zip"
from studio.depth_effects import (
    apply_depth_effect,
    estimate_depth,
    is_depth_model_cached,
    suggest_focus_threshold,
)
from studio.image_io import crop_roi, decode_image_bytes, load_rgb_image, save_rgb_image
from studio import glare, restormer, subjects
from studio.photo_restore import restore_photo
from studio.restoration import add_photo_comparison, build_roi_crops, is_dncnn_available, restore_image
from studio.semantic_archive import ArchiveItem, SemanticArchive, is_siglip_cached

ensure_runtime_dirs()

app = FastAPI(
    title="Intelligent Media Restoration & Semantic Archiving Studio",
    version="1.0.0",
)


@dataclass
class SessionState:
    session_id: str
    session_dir: Path
    source_label: str
    last_used: float = field(default_factory=time.monotonic)
    alignment_params: dict[str, Any] = field(default_factory=dict)
    restore_params: dict[str, Any] = field(default_factory=dict)
    sample_id: str | None = None
    clean_gt_image: np.ndarray | None = None
    alignment: AlignmentResult | None = None
    step2_input_image: np.ndarray | None = None
    used_reference_fallback: bool = False
    # Step 2 artifacts
    degraded_image: np.ndarray | None = None
    baseline_image: np.ndarray | None = None
    photo_image: np.ndarray | None = None
    before_glare: np.ndarray | None = None
    glare_maps: glare.GlareEstimate | None = None
    restormer_raw: np.ndarray | None = None
    restormer_image: np.ndarray | None = None
    deep_image: np.ndarray | None = None
    clean_aligned_image: np.ndarray | None = None
    roi: tuple[int, int, int, int] | None = None
    restoration_metrics: dict[str, Any] | None = None
    gt_alignment_note: str = ""
    baseline_method: str = "nlm"
    # Step 3 artifacts
    selected_restored_source: str = "deep"
    restored_selected_image: np.ndarray | None = None
    depth_maps: dict[str, np.ndarray] = field(default_factory=dict)
    salient_masks: dict[str, np.ndarray] = field(default_factory=dict)
    sam_embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    depth_effect_image: np.ndarray | None = None
    depth_params: dict[str, Any] = field(default_factory=dict)


def _invalidate_depth(sess: SessionState) -> None:
    sess.depth_maps.clear()
    sess.salient_masks.clear()
    sess.sam_embeddings.clear()
    sess.selected_restored_source = "deep"
    sess.restored_selected_image = None
    sess.depth_effect_image = None
    sess.depth_params.clear()
    for png in sess.session_dir.glob("step3_*.png"):
        png.unlink()


def _invalidate_restoration(sess: SessionState) -> None:
    _invalidate_depth(sess)
    for name in ("degraded_image", "baseline_image", "deep_image", "photo_image",
                 "restormer_raw", "restormer_image", "clean_aligned_image", "roi", "restoration_metrics"):
        setattr(sess, name, None)
    sess.before_glare = None
    sess.glare_maps = None
    sess.gt_alignment_note = ""
    sess.restore_params.clear()
    for png in sess.session_dir.glob("step2_*.png"):
        png.unlink()


_SESSIONS: dict[str, SessionState] = {}
MAX_SESSIONS = 8
SESSION_TTL_SECONDS = 3600
_ARCHIVE: SemanticArchive = SemanticArchive(ARCHIVE_DIR)


def _prune_sessions() -> None:
    """Evict only temporary sessions created by this process, never archived scenes."""
    cutoff = time.monotonic() - SESSION_TTL_SECONDS
    for old in sorted(_SESSIONS.values(), key=lambda s: s.last_used):
        if old.last_used > cutoff and len(_SESSIONS) < MAX_SESSIONS:
            break
        _SESSIONS.pop(old.session_id)
        folder = old.session_dir
        if (folder.name == old.session_id and folder.parent == SESSIONS_DIR
                and not folder.is_symlink() and folder.resolve().parent == SESSIONS_DIR.resolve()):
            shutil.rmtree(folder, ignore_errors=True)


@app.exception_handler(StudioError)
async def _studio_error_handler(_request: Request, exc: StudioError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


def _load_samples_manifest() -> list[dict[str, Any]]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return list(data.get("samples", []))
    except (OSError, ValueError):
        return []


def _get_session(session_id: str) -> SessionState:
    sess = _SESSIONS.get(session_id)
    if sess is None:
        raise InputValidationError(
            f"Không tìm thấy phiên làm việc '{session_id}'. Hãy tải ảnh hoặc chọn bộ mẫu để bắt đầu lại.",
            code="session_not_found",
        )
    sess.last_used = time.monotonic()
    return sess


def _session_url(session_id: str, filename: str, bust: bool = False) -> str:
    base = f"/media/sessions/{session_id}/{filename}"
    return f"{base}?v={int(time.time() * 1000)}" if bust else base


def _serialize_archive_item(item: ArchiveItem) -> dict[str, Any]:
    data = item.to_dict()
    data["restored_url"] = f"/media/archive/{item.item_id}/{item.restored_rel}"
    data["depth_effect_url"] = f"/media/archive/{item.item_id}/{item.depth_effect_rel}"
    return data


class RestoreRequest(BaseModel):
    use_restormer: bool = False
    glare_mode: Literal["off", "auto", "manual"] = "off"
    halo_strength: float = Field(default=80, ge=0, le=100)
    streak_strength: float = Field(default=95, ge=0, le=100)
    photo_mode: Literal["auto", "denoise", "night"] = "auto"
    photo_strength: float = Field(default=55, ge=0, le=100)
    shadow_lift: float = Field(default=65, ge=0, le=100)
    baseline_method: str = "nlm"
    baseline_strength: float = Field(default=10.0, ge=1.0, le=35.0)
    synthetic_noise_sigma: float = Field(default=0.0, ge=0.0, le=60.0)
    roi: list[int] | None = None


class RoiRequest(BaseModel):
    x: int
    y: int
    w: int = Field(default=140, ge=24, le=800)
    h: int = Field(default=140, ge=24, le=800)


class DepthRequest(BaseModel):
    source: str = "deep"  # "deep" | "baseline" | "photo" | "restormer"
    blur_strength: float = Field(default=16.0, ge=0.0, le=40.0)
    focus_threshold: float = Field(default=0.50, ge=0.05, le=0.95)
    feather_width: float = Field(default=0.18, ge=0.02, le=0.50)
    invert_focus: bool = False
    bg_desaturate: float = Field(default=0.15, ge=0.0, le=0.90)
    subject_mode: str = "depth"  # "depth" | "auto" | "points"
    subject_points: list[list[float]] = Field(default_factory=list)


class ArchiveAddRequest(BaseModel):
    session_id: str
    title: str = ""
    note: str = ""
    index_source: str = "restored"


class SearchRequest(BaseModel):
    query: str = ""
    top_k: int = Field(default=10, ge=1, le=50)


# ---------------------------------------------------------------------------
# Static Frontend & Media Serving
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise StudioError("Không tìm thấy giao diện web static/index.html.", status_code=500)
    return FileResponse(index_path, headers={"Cache-Control": "no-store"})


@app.get("/static/{filename}")
async def serve_static(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise InputValidationError("Đường dẫn tệp tĩnh không hợp lệ.")
    path = (STATIC_DIR / filename).resolve()
    if not path.exists() or path.parent != STATIC_DIR.resolve():
        raise InputValidationError("Không tìm thấy tài nguyên giao diện.", code="not_found")
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.get("/media/sessions/{session_id}/{filename}")
async def serve_session_media(session_id: str, filename: str) -> FileResponse:
    if any(bad in session_id or bad in filename for bad in ("/", "\\", "..")):
        raise InputValidationError("Đường dẫn media không hợp lệ.")
    target = (SESSIONS_DIR / session_id / filename).resolve()
    root = SESSIONS_DIR.resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise InputValidationError("Đường dẫn media bị từ chối.") from exc
    if not target.exists():
        raise InputValidationError("Ảnh phiên làm việc không tồn tại.", code="media_not_found")
    return FileResponse(target, headers={"Cache-Control": "no-store"})


@app.get("/media/archive/{item_id}/{filename}")
async def serve_archive_media(item_id: str, filename: str) -> FileResponse:
    if filename not in ("restored.png", "depth_effect.png") or any(bad in item_id for bad in ("/", "\\", "..")):
        raise InputValidationError("Đường dẫn ảnh lưu trữ không hợp lệ.")
    target = (ARCHIVE_DIR / "items" / item_id / filename).resolve()
    root = ARCHIVE_DIR.resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise InputValidationError("Đường dẫn ảnh lưu trữ bị từ chối.") from exc
    if not target.exists():
        raise InputValidationError("Không tìm thấy ảnh trong kho lưu trữ.", code="archive_media_not_found")
    return FileResponse(target, headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------------------
# Status & Step 1: Alignment
# ---------------------------------------------------------------------------

@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    return {
        "device": get_device_info(),
        "models": {
            "dncnn": is_dncnn_available(),
            "restormer": restormer.is_available(),
            "flare7kpp": glare.is_available(),
            "depth_anything": is_depth_model_cached(),
            "siglip_multilingual": is_siglip_cached(),
            "isnet_subject": subjects.is_isnet_available(),
            "mobilesam_subject": subjects.is_mobilesam_available(),
        },
        "model_ids": {
            "restoration_baseline": "OpenCV Non-Local Means / Bilateral Filter",
            "restoration_deep": "DnCNN Color Blind (20 layers, cszn/KAIR)",
            "depth": DEPTH_MODEL_ID,
            "semantic": SIGLIP_MODEL_ID,
        },
        "supported_languages": list(SUPPORTED_QUERY_LANGUAGES),
        "archive_count": _ARCHIVE.count(),
        "archive_indexed": _ARCHIVE.has_valid_index(),
        "samples": _load_samples_manifest(),
    }


@app.post("/api/session/start")
async def api_session_start(
    sample_id: str | None = Form(None),
    detector: str = Form("sift"),
    ratio_thresh: float = Form(0.75),
    ransac_thresh: float = Form(4.0),
    files: list[UploadFile] | None = File(None),
    clean_gt: UploadFile | None = File(None),
) -> dict[str, Any]:
    images: list[np.ndarray] = []
    gt_img: np.ndarray | None = None
    source_label = "Ảnh người dùng tải lên"

    if sample_id and sample_id.strip():
        samples = {s["id"]: s for s in _load_samples_manifest()}
        sample = samples.get(sample_id.strip())
        if sample is None:
            raise InputValidationError(
                f"Không tìm thấy bộ ảnh mẫu '{sample_id}'.",
                code="unknown_sample",
            )
        source_label = str(sample["title"])
        for rel_view in sample["views"]:
            images.append(load_rgb_image(SAMPLES_DIR / rel_view))
        if sample.get("clean_gt"):
            gt_img = load_rgb_image(SAMPLES_DIR / sample["clean_gt"])
    else:
        valid_uploads = [f for f in (files or []) if f is not None and (f.filename or "").strip()]
        if len(valid_uploads) < 1 or len(valid_uploads) > 3:
            raise InputValidationError(
                f"Vui lòng tải lên từ 1 đến 3 ảnh cho mỗi cảnh (nhận được {len(valid_uploads)} ảnh).",
                code="invalid_image_count",
            )
        for uf in valid_uploads:
            raw = await uf.read()
            images.append(decode_image_bytes(raw, filename=uf.filename or "image"))
        if clean_gt is not None and (clean_gt.filename or "").strip():
            gt_raw = await clean_gt.read()
            if gt_raw:
                gt_img = decode_image_bytes(gt_raw, filename=clean_gt.filename or "clean_gt")

    ratio = float(np.clip(ratio_thresh, 0.4, 0.95))
    ransac = float(np.clip(ransac_thresh, 1.0, 15.0))
    alignment = align_and_stitch(images, detector=detector, ratio_thresh=ratio, ransac_thresh=ransac)

    session_id = uuid.uuid4().hex[:12]
    session_dir = SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    input_urls: list[str] = []
    for idx, img in enumerate(images):
        fname = f"step1_input_{idx + 1}.png"
        save_rgb_image(img, session_dir / fname)
        input_urls.append(_session_url(session_id, fname))

    save_rgb_image(alignment.reference_image, session_dir / "step1_reference.png")
    ref_url = _session_url(session_id, "step1_reference.png")

    merged_url: str | None = None
    if alignment.merged_image is not None:
        save_rgb_image(alignment.merged_image, session_dir / "step1_merged.png")
        merged_url = _session_url(session_id, "step1_merged.png")

    visual_urls: dict[str, str] = {}
    for key, arr in alignment.visuals.items():
        fname = f"step1_{key}.png"
        save_rgb_image(arr, session_dir / fname)
        visual_urls[key] = _session_url(session_id, fname)

    step2_input = alignment.merged_image if alignment.status in ("accepted", "single_passthrough") else None
    # The diagnostic PNGs and original views are already persisted for the UI/export.
    alignment.visuals.clear()
    _prune_sessions()
    sess = SessionState(
        session_id=session_id,
        session_dir=session_dir,
        source_label=source_label,
        alignment_params={"detector": detector, "ratio_thresh": ratio, "ransac_thresh": ransac},
        sample_id=sample_id.strip() if sample_id else None,
        clean_gt_image=gt_img,
        alignment=alignment,
        step2_input_image=step2_input,
    )
    _SESSIONS[session_id] = sess

    return {
        "session_id": session_id,
        "source_label": source_label,
        "status": alignment.status,
        "reason": alignment.reason,
        "reference_index": alignment.reference_index,
        "stats": alignment.stats,
        "input_urls": input_urls,
        "reference_image_url": ref_url,
        "merged_image_url": merged_url,
        "visuals": visual_urls,
        "has_clean_gt": gt_img is not None,
        "ready_for_restore": step2_input is not None,
    }


@app.post("/api/session/{session_id}/use-reference")
async def api_use_reference(session_id: str) -> dict[str, Any]:
    sess = _get_session(session_id)
    if sess.alignment is None:
        raise InputValidationError("Phiên làm việc chưa hoàn tất Bước 1.")
    _invalidate_restoration(sess)
    sess.step2_input_image = sess.alignment.reference_image.copy()
    sess.used_reference_fallback = True
    return {
        "session_id": session_id,
        "ready_for_restore": True,
        "used_reference_fallback": True,
        "active_input_url": _session_url(session_id, "step1_reference.png"),
        "message": f"Đã chọn xử lý riêng ảnh tham chiếu (#{sess.alignment.reference_index + 1}) cho Bước 2.",
    }


# ---------------------------------------------------------------------------
# Step 2: Restoration (Denoising) + Fast ROI Re-crop
# ---------------------------------------------------------------------------

@app.post("/api/session/{session_id}/restore")
async def api_session_restore(session_id: str, req: RestoreRequest) -> dict[str, Any]:
    sess = _get_session(session_id)
    if sess.step2_input_image is None:
        raise InputValidationError(
            "Bước 1 đang ở trạng thái từ chối (rejected). Hãy nhấn 'Tiếp tục Bước 2 với ảnh tham chiếu' trước khi phục hồi ảnh.",
            code="alignment_rejected",
        )

    roi_tuple: tuple[int, int, int, int] | None = None
    if req.roi is not None and len(req.roi) == 4:
        roi_tuple = (int(req.roi[0]), int(req.roi[1]), int(req.roi[2]), int(req.roi[3]))

    valid = None if sess.used_reference_fallback else sess.alignment.valid_pixels
    # Input is fixed within one session. Switching to the reference clears all results.
    # Synthetic noise is deterministic for each sigma.
    prev = sess.restore_params
    same_input = prev.get("synthetic_noise_sigma") == req.synthetic_noise_sigma
    same_baseline = (same_input and prev.get("baseline_method") == req.baseline_method
                     and prev.get("baseline_strength") == req.baseline_strength)
    res = restore_image(
        sess.step2_input_image,
        clean_gt=sess.clean_gt_image,
        baseline_method=req.baseline_method,
        baseline_strength=req.baseline_strength,
        roi=roi_tuple or sess.roi,
        cached_deep=sess.deep_image if same_input else None,
        cached_baseline=sess.baseline_image if same_baseline else None,
        synthetic_noise_sigma=req.synthetic_noise_sigma,
        valid_pixels=valid,
    )
    photo, photo_info = restore_photo(
        res.degraded_image, mode=req.photo_mode, strength=req.photo_strength,
        shadows=req.shadow_lift, valid_pixels=valid,
    )
    maps, glare_info = glare.plan(
        res.degraded_image, mode="off" if req.photo_mode == "denoise" else req.glare_mode,
        halo=req.halo_strength, streak=req.streak_strength, median=photo_info["median_luma"],
        cached=sess.glare_maps if same_input else None,
    )
    photo_info["glare"] = glare_info
    apply_correction = glare_info["status"] == "applied"
    before_glare = photo
    if apply_correction:
        # Remove flare in the same exposure space as the model. Lifting
        # shadows first leaves dark bands where bright rays used to be.
        corrected = glare.apply_glare(res.degraded_image, maps, glare_info["halo"], glare_info["streak"], valid)
        if np.array_equal(corrected, res.degraded_image):
            glare_info.update(status="weak", halo=0., streak=0.)
            apply_correction = False
        else:
            res.crops["before_glare_crop"] = crop_roi(before_glare, res.roi)
            photo, _ = restore_photo(
                corrected, mode="night", strength=req.photo_strength,
                shadows=photo_info["applied_shadows"], valid_pixels=valid,
            )
    add_photo_comparison(res, photo)
    raw = restored = None
    if req.use_restormer:
        # Reuse only raw inference. DnCNN and the adaptive filter are independent branches.
        raw = sess.restormer_raw if same_input else None
        if raw is None:
            raw = restormer.denoise(res.degraded_image, valid)
        restored = raw
        if apply_correction:
            restored = glare.apply_glare(raw, maps, glare_info["halo"], glare_info["streak"], valid)
        lift = photo_info["applied_shadows"]
        if lift:
            restored, _ = restore_photo(restored, mode="night", strength=0, shadows=lift, valid_pixels=valid)
        add_photo_comparison(res, restored, "restormer")

    _invalidate_restoration(sess)
    sess.restore_params = req.model_dump(exclude={"roi"})
    sess.restore_params["photo_info"] = photo_info
    sess.before_glare = before_glare if apply_correction else None
    sess.glare_maps = maps
    sess.restormer_raw = raw
    sess.restormer_image = restored
    sess.photo_image = photo
    sess.degraded_image = res.degraded_image
    sess.baseline_image = res.baseline_image
    sess.deep_image = res.deep_image
    sess.clean_aligned_image = res.clean_aligned
    sess.roi = res.roi
    sess.restoration_metrics = res.metrics
    sess.gt_alignment_note = res.gt_alignment_note
    sess.baseline_method = res.baseline_method

    sdir = sess.session_dir
    save_rgb_image(res.degraded_image, sdir / "step2_degraded.png")
    save_rgb_image(res.baseline_image, sdir / "step2_baseline.png")
    save_rgb_image(photo, sdir / "step2_photo.png")
    before_glare_url = None
    if apply_correction:
        save_rgb_image(before_glare, sdir / "step2_before_glare.png")
        before_glare_url = _session_url(session_id, "step2_before_glare.png", bust=True)
    restormer_url = raw_url = None
    if restored is not None:
        save_rgb_image(restored, sdir / "step2_restormer.png")
        restormer_url = _session_url(session_id, "step2_restormer.png", bust=True)
        raw_url = restormer_url
        if raw is not restored:
            save_rgb_image(raw, sdir / "step2_restormer_raw.png")
            raw_url = _session_url(session_id, "step2_restormer_raw.png", bust=True)
    save_rgb_image(res.deep_image, sdir / "step2_deep.png")
    save_rgb_image(res.deep_image, sdir / "step2_restored.png")

    crop_urls: dict[str, str] = {}
    for key, arr in res.crops.items():
        fname = f"step2_{key}.png"
        save_rgb_image(arr, sdir / fname)
        crop_urls[key] = _session_url(session_id, fname, bust=True)

    error_urls: dict[str, str] | None = None
    if res.error_maps is not None:
        error_urls = {}
        for key, arr in res.error_maps.items():
            fname = f"step2_{key}.png"
            save_rgb_image(arr, sdir / fname)
            error_urls[key] = _session_url(session_id, fname, bust=True)

    clean_url: str | None = None
    if res.clean_aligned is not None:
        save_rgb_image(res.clean_aligned, sdir / "step2_clean_aligned.png")
        clean_url = _session_url(session_id, "step2_clean_aligned.png", bust=True)

    h, w = res.degraded_image.shape[:2]
    return {
        "session_id": session_id,
        "baseline_method": res.baseline_method,
        "image_size": [w, h],
        "roi": list(res.roi),
        "degraded_url": _session_url(session_id, "step2_degraded.png", bust=True),
        "baseline_url": _session_url(session_id, "step2_baseline.png", bust=True),
        "photo_url": _session_url(session_id, "step2_photo.png", bust=True),
        "photo_info": photo_info,
        "before_glare_url": before_glare_url,
        "restormer_url": restormer_url,
        "restormer_raw_url": raw_url,
        "deep_url": _session_url(session_id, "step2_deep.png", bust=True),
        "clean_aligned_url": clean_url,
        "crops": crop_urls,
        "error_maps": error_urls,
        "metrics": res.metrics,
        "gt_alignment_note": res.gt_alignment_note,
    }


@app.post("/api/session/{session_id}/roi")
async def api_session_roi(session_id: str, req: RoiRequest) -> dict[str, Any]:
    sess = _get_session(session_id)
    if sess.degraded_image is None or sess.baseline_image is None or sess.deep_image is None:
        raise InputValidationError("Cần chạy Bước 2 (Phục hồi ảnh) trước khi đổi vùng zoom chi tiết.")

    clamped, crops = build_roi_crops(
        sess.degraded_image,
        sess.baseline_image,
        sess.deep_image,
        (req.x, req.y, req.w, req.h),
        clean_aligned=sess.clean_aligned_image,
    )
    if sess.before_glare is not None:
        crops["before_glare_crop"] = crop_roi(sess.before_glare, clamped)
    if sess.photo_image is not None:
        crops["photo_crop"] = crop_roi(sess.photo_image, clamped)
    if sess.restormer_image is not None:
        crops["restormer_crop"] = crop_roi(sess.restormer_image, clamped)
    sess.roi = clamped
    crop_urls: dict[str, str] = {}
    for key, arr in crops.items():
        fname = f"step2_{key}.png"
        save_rgb_image(arr, sess.session_dir / fname)
        crop_urls[key] = _session_url(session_id, fname, bust=True)

    return {
        "session_id": session_id,
        "roi": list(clamped),
        "crops": crop_urls,
    }


# ---------------------------------------------------------------------------
# Step 3: Depth-Aware Portrait Processing
# ---------------------------------------------------------------------------

@app.post("/api/session/{session_id}/depth")
async def api_session_depth(session_id: str, req: DepthRequest) -> dict[str, Any]:
    sess = _get_session(session_id)
    if sess.deep_image is None or sess.baseline_image is None:
        raise InputValidationError("Cần hoàn tất Bước 2 (Phục hồi ảnh) trước khi sang Bước 3 (Xử lý theo chiều sâu).")

    src_key = req.source.strip().lower()
    sources = {"deep": sess.deep_image, "baseline": sess.baseline_image,
               "photo": sess.photo_image, "restormer": sess.restormer_image}
    restored_img = sources.get(src_key)
    if restored_img is None:
        raise InputValidationError("Hãy chọn nguồn đã chạy ở Bước 2 (photo, deep, baseline hoặc restormer).")

    mode = req.subject_mode.strip().lower()
    if mode not in ("depth", "auto", "points"):
        raise InputValidationError(
            "Chế độ chọn chủ thể không hợp lệ (chọn depth, auto hoặc points).",
            code="invalid_subject_mode",
        )
    validated_points = subjects.validate_points(req.subject_points) if mode == "points" else []

    if src_key not in sess.depth_maps:
        sess.depth_maps[src_key] = estimate_depth(restored_img)
    depth_map = sess.depth_maps[src_key]
    suggested_threshold = round(suggest_focus_threshold(depth_map), 2)

    subject_mask: np.ndarray | None = None
    effective_mode = mode
    subject_note = ""
    if mode == "auto":
        if src_key not in sess.salient_masks:
            sess.salient_masks[src_key] = subjects.salient(restored_img)
        cand = sess.salient_masks[src_key]
        cov = float((cand > 0.5).mean())
        if 0.002 < cov < 0.98:
            subject_mask = cand
            subject_note = "IS-Net đã tự động tách chủ thể và kết hợp bản đồ độ sâu."
        else:
            effective_mode = "fallback"
            subject_mask = None
            subject_note = (
                "IS-Net không tách được chủ thể rõ ràng trên cảnh này, đã tự động dùng bản đồ độ sâu. "
                "Bạn có thể chuyển sang 'Chấm điểm (MobileSAM)' để chọn thủ công."
            )
    elif mode == "points":
        if src_key not in sess.sam_embeddings:
            sess.sam_embeddings[src_key] = subjects.encode(restored_img)
        subject_mask = subjects.segment(sess.sam_embeddings[src_key], restored_img.shape, validated_points)
        fg_cnt = sum(1 for p in validated_points if p[2] == 1)
        bg_cnt = len(validated_points) - fg_cnt
        subject_note = f"MobileSAM tách chủ thể theo {fg_cnt} điểm giữ" + (
            f" và {bg_cnt} điểm loại nền." if bg_cnt else "."
        )

    effect = apply_depth_effect(
        restored_img,
        depth_map,
        blur_strength=req.blur_strength,
        focus_threshold=req.focus_threshold,
        feather_width=req.feather_width,
        invert_focus=req.invert_focus,
        bg_desaturate=req.bg_desaturate,
        subject_mask=subject_mask,
    )
    previous = sess.depth_params
    source_changed = previous.get("source") != src_key
    mask_changed = (
        source_changed
        or previous.get("effective_subject_mode") != effective_mode
        or previous.get("subject_points") != validated_points
        or any(
            previous.get(k) != getattr(req, k)
            for k in ("focus_threshold", "feather_width", "invert_focus", "subject_mode")
        )
    )
    sess.depth_effect_image = effect.effect_image
    sess.selected_restored_source = src_key
    sess.restored_selected_image = restored_img
    sess.depth_params = {
        **req.model_dump(),
        "subject_mode": mode,
        "subject_points": validated_points,
        "effective_subject_mode": effective_mode,
    }

    # Persist restored image AND depth-effect image separately (PDF §3.3)
    sdir = sess.session_dir
    if source_changed:
        save_rgb_image(restored_img, sdir / "step2_restored.png")
        save_rgb_image(effect.depth_vis, sdir / "step3_depth_vis.png")
    if mask_changed:
        save_rgb_image(effect.soft_mask_vis, sdir / "step3_soft_mask.png")
        save_rgb_image(effect.boundary_vis, sdir / "step3_boundary.png")
    save_rgb_image(effect.effect_image, sdir / "step3_depth_effect.png")

    return {
        "session_id": session_id,
        "source": src_key,
        "params": sess.depth_params,
        "suggested_threshold": suggested_threshold,
        "subject_mode": mode,
        "effective_subject_mode": effective_mode,
        "subject_note": subject_note,
        "restored_url": _session_url(session_id, "step2_restored.png", bust=True),
        "depth_vis_url": _session_url(session_id, "step3_depth_vis.png", bust=True),
        "soft_mask_vis_url": _session_url(session_id, "step3_soft_mask.png", bust=True),
        "boundary_vis_url": _session_url(session_id, "step3_boundary.png", bust=True),
        "depth_effect_url": _session_url(session_id, "step3_depth_effect.png", bust=True),
    }


@app.get("/api/session/{session_id}/export")
async def api_session_export(session_id: str) -> Response:
    sess = _get_session(session_id)
    buf = io.BytesIO()
    report = {
        "session_id": session_id,
        "source_label": sess.source_label,
        "step1_alignment": {
            "params": sess.alignment_params,
            "status": sess.alignment.status if sess.alignment else None,
            "reason": sess.alignment.reason if sess.alignment else None,
            "stats": sess.alignment.stats if sess.alignment else None,
            "used_reference_fallback": sess.used_reference_fallback,
        },
        "step2_restoration": {
            **sess.restore_params,
            "baseline_method": sess.baseline_method,
            "roi": list(sess.roi) if sess.roi else None,
            "metrics": sess.restoration_metrics,
            "gt_alignment_note": sess.gt_alignment_note,
        },
        "step3_depth": {
            "source": sess.selected_restored_source,
            "params": sess.depth_params,
        },
    }
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report.json", json.dumps(report, ensure_ascii=False, indent=2))
        for png in sorted(sess.session_dir.glob("*.png")):
            zf.write(png, arcname=png.name)

    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="studio_session_{session_id}.zip"'},
    )


# ---------------------------------------------------------------------------
# Step 4: Semantic Archive, Multilingual Search, Export/Import & Rebuild
# ---------------------------------------------------------------------------

@app.post("/api/archive/add")
async def api_archive_add(req: ArchiveAddRequest) -> dict[str, Any]:
    sess = _get_session(req.session_id)
    if sess.restored_selected_image is None or sess.depth_effect_image is None:
        raise InputValidationError(
            "Hãy hoàn tất Bước 2 và Bước 3 để có đủ cả ảnh đã phục hồi và ảnh hiệu ứng chiều sâu trước khi lưu vào bộ sưu tập.",
            code="incomplete_pipeline",
        )
    title = req.title.strip() or sess.source_label
    meta = {
        "note": req.note.strip(),
        "source_label": sess.source_label,
        "alignment_status": sess.alignment.status if sess.alignment else None,
        "restoration_source": sess.selected_restored_source,
        "restoration_params": sess.restore_params,
        "alignment_params": sess.alignment_params,
        "metrics": sess.restoration_metrics,
        "depth_params": sess.depth_params,
        "sample_id": sess.sample_id,
        "pipeline_version": 2,
    }
    item = _ARCHIVE.add_item(
        restored_img=sess.restored_selected_image,
        depth_effect_img=sess.depth_effect_image,
        title=title,
        metadata=meta,
        index_source=req.index_source,
    )
    return {
        "item": _serialize_archive_item(item),
        "archive_count": _ARCHIVE.count(),
    }


def _process_sample_for_archive(sample: dict[str, Any]) -> ArchiveItem:
    images = [load_rgb_image(SAMPLES_DIR / rel) for rel in sample["views"]]
    alignment = align_and_stitch(images)
    if alignment.merged_image is None:
        raise InputValidationError(alignment.reason, code="sample_alignment_rejected")
    restoration = restore_image(alignment.merged_image, valid_pixels=alignment.valid_pixels)
    restored = restoration.deep_image
    params = DepthRequest()
    core_depth_params = params.model_dump(exclude={"subject_mode", "subject_points"})
    effect = apply_depth_effect(
        restored,
        estimate_depth(restored),
        **params.model_dump(exclude={"source", "subject_mode", "subject_points"}),
    )
    return _ARCHIVE.add_item(
        restored, effect.effect_image, str(sample["title"]),
        metadata={
            "sample_id": sample["id"], "seeded_sample": sample["id"],
            "restoration_source": "deep", "pipeline_version": 2,
            "source_credit": sample.get("source_credit", ""),
            "suggested_queries": sample.get("suggested_queries", []),
            "alignment_status": alignment.status,
            "depth_params": core_depth_params,
        }, item_id=f"sample_{sample['id']}",
    )


@app.post("/api/archive/seed-samples")
async def api_archive_seed_samples() -> dict[str, Any]:
    """Populate the archive with the 4 non-error built-in sample scenes for instant semantic search."""
    samples = _load_samples_manifest()
    added: list[str] = []
    existing = _ARCHIVE.list_items()
    existing_ids = {it.item_id for it in existing}
    completed = {it.metadata.get("sample_id") for it in existing if it.metadata.get("pipeline_version") == 2}
    skipped: list[str] = []
    legacy = [it.item_id for it in existing if it.metadata.get("seeded_sample") and it.metadata.get("pipeline_version") != 2]

    for sample in samples:
        if sample.get("category") == "error_case":
            continue
        item_id = f"sample_{sample['id']}"
        if item_id in existing_ids or sample["id"] in completed:
            skipped.append(item_id)
            continue
        _process_sample_for_archive(sample)
        added.append(item_id)

    return {
        "added_ids": added,
        "skipped_ids": skipped,
        "legacy_ids": legacy,
        "archive_count": _ARCHIVE.count(),
        "items": [_serialize_archive_item(it) for it in _ARCHIVE.list_items()],
    }


@app.post("/api/archive/seed-real-photos")
async def api_archive_seed_real_photos() -> dict[str, Any]:
    """Import the curated 18-scene real-photo showcase archive idempotently."""
    if not SHOWCASE_ARCHIVE_ZIP.is_file():
        raise InputValidationError(
            "Chưa tìm thấy gói kho ảnh thực tế (showcase_collection.zip).",
            code="showcase_bundle_missing",
            hint="Chạy lệnh: python scripts/build_showcase_archive.py để tạo gói kho ảnh thực tế.",
        )
    bundle_ids: list[str] = []
    with zipfile.ZipFile(SHOWCASE_ARCHIVE_ZIP, "r") as zf:
        for member in sorted(zf.namelist()):
            parts = Path(member).parts
            if len(parts) == 3 and parts[0] == "items" and parts[2] == "meta.json":
                bundle_ids.append(parts[1])
    existing_ids = {it.item_id for it in _ARCHIVE.list_items()}
    new_ids = [item_id for item_id in bundle_ids if item_id not in existing_ids]
    skipped_ids = [item_id for item_id in bundle_ids if item_id in existing_ids]
    if new_ids:
        _ARCHIVE.import_zip(SHOWCASE_ARCHIVE_ZIP, rebuild=True)
    return {
        "added_ids": new_ids,
        "skipped_ids": skipped_ids,
        "archive_count": _ARCHIVE.count(),
        "items": [_serialize_archive_item(it) for it in _ARCHIVE.list_items()],
    }


@app.get("/api/archive/items")
async def api_archive_items() -> dict[str, Any]:
    return {
        "archive_count": _ARCHIVE.count(),
        "archive_indexed": _ARCHIVE.has_valid_index(),
        "model_id": _ARCHIVE.embedder.model_id,
        "supported_languages": list(_ARCHIVE.embedder.supported_languages),
        "items": [_serialize_archive_item(it) for it in _ARCHIVE.list_items()],
    }


@app.post("/api/archive/search")
async def api_archive_search(req: SearchRequest) -> dict[str, Any]:
    hits = _ARCHIVE.search(req.query, top_k=req.top_k)
    return {
        "query": req.query.strip(),
        "model_id": _ARCHIVE.embedder.model_id,
        "supported_languages": list(_ARCHIVE.embedder.supported_languages),
        "total_archive_items": _ARCHIVE.count(),
        "results": [
            {
                "item": _serialize_archive_item(h.item),
                "cosine_similarity": h.cosine_similarity,
                "match_score": h.match_score,
            }
            for h in hits
        ],
    }


@app.get("/api/archive/export")
async def api_archive_export() -> Response:
    if _ARCHIVE.count() == 0:
        raise InputValidationError(
            "Bộ sưu tập hiện đang trống, chưa có cảnh nào để xuất.",
            code="empty_archive",
        )
    with tempfile.TemporaryDirectory(prefix="studio_exp_") as tmp_dir:
        zip_path = Path(tmp_dir) / "semantic_archive_bundle.zip"
        _ARCHIVE.export_zip(zip_path)
        payload = zip_path.read_bytes()
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="semantic_archive_bundle.zip"'},
    )


@app.post("/api/archive/import")
async def api_archive_import(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise InputValidationError("Tệp ZIP tải lên rỗng.", code="empty_zip")
    if len(raw) > MAX_UPLOAD_BYTES * 5:
        raise InputValidationError("Tệp ZIP vượt quá giới hạn dung lượng (100 MB).", code="zip_too_large")

    with tempfile.TemporaryDirectory(prefix="studio_imp_") as tmp_dir:
        tmp_zip = Path(tmp_dir) / "upload.zip"
        tmp_zip.write_bytes(raw)
        imported = _ARCHIVE.import_zip(tmp_zip, rebuild=True)

    return {
        "imported_count": imported,
        "total_items": _ARCHIVE.count(),
        "indexed_count": _ARCHIVE.count(),
        "items": [_serialize_archive_item(it) for it in _ARCHIVE.list_items()],
    }


@app.post("/api/archive/rebuild")
async def api_archive_rebuild() -> dict[str, Any]:
    indexed = _ARCHIVE.rebuild_index()
    return {
        "indexed_count": indexed,
        "total_items": _ARCHIVE.count(),
        "message": f"Đã dựng lại chỉ mục tìm kiếm cho {indexed} cảnh từ ổ đĩa.",
    }
