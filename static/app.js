/* Interactive 4-Step Studio SPA Controller */

const state = {
  sessionId: null,
  step1: null,
  step2: null,
  step3: null,
  step1ActiveTab: "merged",
  depthTimer: null,
  depthVersion: 0,
  depthQueue: Promise.resolve(),
  depthPending: false,
  subjectPoints: [],
  subjectPointLabel: 1,
  lastArchivedId: null,
};

const $ = (id) => document.getElementById(id);

function showLoading(msg = "Đang xử lý...") {
  $("loading-text").textContent = msg;
  $("loading-overlay").classList.remove("hidden");
}

function hideLoading() {
  $("loading-overlay").classList.add("hidden");
}

function showAlert(title, message, type = "info", hint = "") {
  const box = $("alert-box");
  box.className = `alert ${type}`;
  $("alert-title").textContent = title;
  $("alert-message").textContent = message;
  $("alert-hint").textContent = hint || "";
  box.classList.remove("hidden");
}

function hideAlert() {
  $("alert-box").classList.add("hidden");
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  const contentType = res.headers.get("content-type") || "";
  let data = null;
  if (contentType.includes("application/json")) {
    data = await res.json();
  }
  if (!res.ok) {
    const msg = (data && (data.message || data.detail)) || `Lỗi HTTP ${res.status}`;
    const hint = (data && data.hint) || "";
    const err = new Error(msg);
    err.hint = hint;
    err.code = data?.error;
    throw err;
  }
  return data;
}

function switchStep(stepNum) {
  for (let i = 1; i <= 4; i++) {
    $(`tab-step-${i}`).classList.toggle("active", i === stepNum);
    $(`panel-step-${i}`).classList.toggle("active", i === stepNum);
  }
}

/* ======================== STATUS & SAMPLES ======================== */
async function refreshStatus() {
  try {
    const st = await apiFetch("/api/status");
    const dev = st.device;
    const devPill = $("pill-device");
    devPill.textContent =
      dev.device === "cuda"
        ? `GPU: ${dev.name} (${dev.vram_mb} MB)`
        : `Thiết bị: ${dev.name}`;
    devPill.className = `pill ${dev.device === "cuda" ? "pill-ok" : ""}`;

    const m = st.models;
    $("glare-mode").dataset.available = m.flare7kpp ? "yes" : "no";
    syncGlareControls();
    $("use-restormer").disabled = !m.restormer;
    $("restormer-status").textContent = m.restormer
      ? "Tùy chọn, chạy chậm hơn trên CPU. Chọn Chỉ khử nhiễu để so ở độ sáng gốc."
      : "Chưa có mô hình tùy chọn. Chạy python -m scripts.download_models --restormer rồi tải lại trang.";
    const readyCount = [m.dncnn, m.depth_anything, m.siglip_multilingual].filter(Boolean).length;
    const modeSelect = $("depth-subject-mode");
    const autoOpt = modeSelect.querySelector('[value="auto"]');
    const pointsOpt = modeSelect.querySelector('[value="points"]');
    if (autoOpt) autoOpt.disabled = !m.isnet_subject;
    if (pointsOpt) pointsOpt.disabled = !m.mobilesam_subject;
    if ((modeSelect.value === "auto" && !m.isnet_subject) || (modeSelect.value === "points" && !m.mobilesam_subject)) {
      modeSelect.value = "depth";
    }
    const missingSubjects = [];
    if (!m.isnet_subject) missingSubjects.push("IS-Net");
    if (!m.mobilesam_subject) missingSubjects.push("MobileSAM");
    $("subject-model-status").textContent =
      missingSubjects.length === 0
        ? "IS-Net & MobileSAM đã sẵn sàng (chạy offline trên CPU)."
        : `Chưa có mô hình tách chủ thể (${missingSubjects.join(", ")}). Chạy python -m scripts.download_models --subject rồi tải lại trang.`;
    syncSubjectControls();
    const modPill = $("pill-models");
    modPill.textContent = `Cache chính (ước tính): ${readyCount}/3`;
    modPill.title = `Thiếu cache trên đĩa: ${Object.keys(m).filter(k => !m[k]).join(", ") || "không"}. Mô hình đã nạp trong RAM vẫn dùng được. File cache chưa bảo đảm nạp thành công.`;
    modPill.className = `pill ${readyCount === 3 ? "pill-ok" : "pill-warn"}`;

    $("pill-langs").textContent = `Tìm kiếm: ${st.supported_languages.join(" & ")}`;
    $("pill-archive").textContent = `Kho ảnh: ${st.archive_count} cảnh`;

    const bar = $("sample-bar");
    bar.innerHTML = "";
    (st.samples || []).forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `sample-btn ${s.category === "error_case" ? "sample-error" : ""}`;
      btn.dataset.sampleId = s.id;
      btn.innerHTML = `<strong>${escapeHtml(s.title)}</strong><span>${escapeHtml(s.description)}</span>`;
      btn.addEventListener("click", () => startSessionFromSample(s.id));
      bar.appendChild(btn);
    });
  } catch (err) {
    showAlert("Lỗi kết nối hệ thống", err.message, "error", err.hint);
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

/* ======================== STEP 1: ALIGNMENT ======================== */
async function startSessionFromSample(sampleId) {
  hideAlert();
  const fd = new FormData();
  fd.append("sample_id", sampleId);
  fd.append("detector", $("detector-select").value);
  fd.append("ratio_thresh", $("ratio-input").value);
  fd.append("ransac_thresh", $("ransac-input").value);
  await runStep1(fd, `Đang nạp và căn chỉnh bộ mẫu "${sampleId}"...`);
}

async function runStep1(formData, loadingText) {
  resetDepthUI();
  showLoading(loadingText);
  try {
    const start = performance.now();
    const data = await apiFetch("/api/session/start", { method: "POST", body: formData });
    resetProcessingControls();
    if (!formData.has("sample_id") && !data.has_clean_gt) {
      $("glare-mode").value = $("glare-mode").disabled ? "off" : "auto";
      syncGlareControls();
      $("step2-forward-source").value = "photo";
      $("wipe-source").value = "photo";
    }
    data.elapsed = performance.now() - start;
    state.sessionId = data.session_id;
    state.step1 = data;
    state.step2 = null;
    state.step3 = null;
    $("btn-goto-step3").classList.add("hidden");

    $("step2-results").classList.add("hidden");
    $("step3-results").classList.add("hidden");
    $("tab-step-3").disabled = true;
    $("btn-archive-save").disabled = true;
    $("archive-title").value = data.source_label || "";
    $("archive-index-source").value = "restored";

    renderStep1(data);
    if (data.status === "rejected") {
      showAlert(
        "Bước 1 bị từ chối (Rejected)",
        data.reason,
        "error",
        "Bạn có thể xem cặp điểm chẩn đoán bên dưới hoặc nhấn nút 'Tiếp tục Bước 2 chỉ với ảnh tham chiếu' để tiếp tục quy trình."
      );
    } else {
      showAlert("Bước 1 hoàn tất", data.reason, "success");
    }
    return data;
  } catch (err) {
    showAlert("Lỗi đầu vào Bước 1", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

function renderStep1(data) {
  $("step1-results").classList.remove("hidden");
  const badge = $("step1-badge");
  badge.className = `badge ${data.status}`;
  badge.textContent =
    data.status === "accepted"
      ? "ACCEPTED"
      : data.status === "rejected"
      ? "REJECTED"
      : "ẢNH ĐƠN";

  $("step1-reason").textContent = data.reason;

  const st = data.stats || {};
  const single = data.status === "single_passthrough";
  const panorama = st.projection === "translation_seam";
  const method = single ? "Ảnh đơn" : panorama ? "Ghép ngang · Tự chọn đường nối" :
    data.status === "accepted" ? "Ghép phối cảnh" : "Không đủ điều kiện ghép";
  $("step1-summary").textContent = method + " · " + (data.elapsed / 1000).toFixed(2) + " giây" +
    (panorama ? " · Các số liệu RANSAC bên dưới mô tả bước kiểm tra trước khi ghép." : "");
  $("download-panorama").classList.toggle("hidden", data.status !== "accepted");
  $("download-panorama").href = data.merged_image_url || "";
  const statsItems = [
    ["Trạng thái", data.status.toUpperCase()],
    ["Ảnh tham chiếu", `#${(data.reference_index || 0) + 1}`],
    ["Matches trước lọc", st.raw_matches ?? 0],
    ["Matches sau lọc", st.filtered_matches ?? 0],
    ["RANSAC Inliers", st.inliers ?? 0],
    ["Tỷ lệ Inlier", single ? "—" : `${((st.inlier_ratio || 0) * 100).toFixed(1)}%`],
    ["Vùng chồng lấp", single ? "—" : `${((st.overlap_ratio || 0) * 100).toFixed(1)}%`],
    ["Ảnh sạch GT", data.has_clean_gt ? "Có" : "Không"],
  ];
  $("step1-stats").innerHTML = statsItems
    .map(([k, v]) => `<div class="stat-box"><div class="k">${k}</div><div class="v">${v}</div></div>`)
    .join("");

  $("btn-use-reference").classList.toggle("hidden", data.status !== "rejected");
  $("btn-goto-step2").classList.toggle("hidden", !data.ready_for_restore);
  $("tab-step-2").disabled = !data.ready_for_restore;

  // Enable/disable visual tabs based on available visuals
  document.querySelectorAll("#step1-visual-tabs .vtab").forEach((btn) => {
    const key = btn.dataset.target;
    const hasImg = key === "merged" ? Boolean(data.merged_image_url || data.reference_image_url) : Boolean(data.visuals && data.visuals[key]);
    btn.disabled = !hasImg;
    btn.style.opacity = hasImg ? "1" : "0.4";
  });

  selectStep1Visual(data.status === "rejected" && data.visuals?.raw_matches ? "raw_matches" : "merged");
}

function selectStep1Visual(key) {
  if (!state.step1) return;
  state.step1ActiveTab = key;
  document.querySelectorAll("#step1-visual-tabs .vtab").forEach((b) => {
    b.classList.toggle("active", b.dataset.target === key);
  });

  const url =
    key === "merged"
      ? state.step1.merged_image_url || state.step1.reference_image_url
      : state.step1.visuals?.[key];
  if (url) {
    $("step1-main-img").src = url;
  }
  $("step1-mask-legend").classList.toggle("hidden", key !== "valid_mask");
}

async function handleUseReference() {
  if (!state.sessionId) return;
  showLoading("Đang chuyển sang chế độ ảnh tham chiếu...");
  try {
    const res = await apiFetch(`/api/session/${state.sessionId}/use-reference`, { method: "POST" });
    state.step1.ready_for_restore = true;
    $("tab-step-2").disabled = false;
    $("btn-goto-step2").classList.remove("hidden");
    $("btn-use-reference").classList.add("hidden");
    showAlert("Đã kích hoạt ảnh tham chiếu", res.message, "success");
    switchStep(2);
    await runStep2();
  } catch (err) {
    showAlert("Lỗi chuyển ảnh tham chiếu", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

/* ======================== STEP 2: RESTORATION ======================== */
function markRestoreStale() {
  if (!state.step2) return;
  state.step2 = null;
  resetDepthUI();
  $("step2-results").classList.add("hidden");
  $("btn-goto-step3").classList.add("hidden");
  $("tab-step-3").disabled = true;
  $("restore-stale").classList.remove("hidden");
  hideAlert();
}

function syncGlareControls() {
  const available = $("glare-mode").dataset.available === "yes";
  const denoiseOnly = $("photo-mode").value === "denoise";
  $("glare-mode").disabled = !available || denoiseOnly;
  const disabled = $("glare-mode").disabled || $("glare-mode").value === "off";
  $("halo-strength").disabled = $("streak-strength").disabled = disabled;
  $("glare-help").textContent = !available
    ? "Cài mô hình tùy chọn bằng python -m scripts.download_models --flare rồi tải lại trang."
    : denoiseOnly ? "Chọn Tự động hoặc Ban đêm để dùng giảm lóa."
    : "Ảnh thực tế và Restormer dùng chung vùng lóa. Vệt mảnh, bóng phản xạ màu và tia nắng có thể còn lại.";
}

function updateWipe() {
  const data = state.step2;
  if (!data) return;
  const zoom = Number($("wipe-zoom").value);
  const source = $("wipe-source").value;
  const image = key => zoom ? data.crops[key + "_crop"] : data[key + "_url"];
  $("wipe-input").src = image($("wipe-left").value);
  $("wipe-left-label").textContent = $("wipe-left").selectedOptions[0].text;
  $("wipe-deep").src = image(source);
  $("wipe-label").textContent = $("wipe-source").selectedOptions[0].text;
  const style = $("restore-wipe").style;
  style.width = zoom ? data.roi[2] * zoom + "px" : "";
  style.maxWidth = zoom ? "none" : "";
  style.imageRendering = zoom > 1 ? "pixelated" : "";
}

async function runStep2() {
  if (!state.sessionId) return;
  resetDepthUI();
  hideAlert();
  const extra = $("use-restormer").checked;
  showLoading(extra
    ? "Đang chạy Restormer theo từng vùng ảnh và so với các phương pháp khác. CPU có thể mất vài phút…"
    : "Đang xử lý ảnh thực tế và so sánh với Baseline, DnCNN...");
  try {
    const body = {
      use_restormer: extra,
      glare_mode: $("glare-mode").disabled ? "off" : $("glare-mode").value,
      halo_strength: Number($("halo-strength").value),
      streak_strength: Number($("streak-strength").value),
      photo_mode: $("photo-mode").value,
      photo_strength: Number($("photo-strength").value),
      shadow_lift: Number($("shadow-lift").value),
      baseline_method: $("baseline-method").value,
      baseline_strength: parseFloat($("baseline-strength").value),
      synthetic_noise_sigma: parseFloat($("synthetic-sigma").value),
    };
    const data = await apiFetch(`/api/session/${state.sessionId}/restore`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (extra && !data.restormer_url) throw new Error("Máy chủ chưa hỗ trợ Restormer. Hãy khởi động lại máy chủ.");
    state.step2 = data;
    renderStep2(data);
    $("tab-step-3").disabled = false;
    $("btn-goto-step3").classList.remove("hidden");
    showAlert("Bước 2 hoàn tất", "Đã xử lý các phương pháp trên cùng đầu vào. Nhấn vào ảnh đầu vào để soi chi tiết.", "success");
    return data;
  } catch (err) {
    showAlert("Lỗi Bước 2 (Phục hồi ảnh)", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

function setRestormerResults(enabled) {
  for (const id of ["restormer-card", "restormer-crop-card", "restormer-error-card", "download-restormer"]) {
    $(id).classList.toggle("hidden", !enabled);
  }
  for (const id of ["wipe-source", "step2-forward-source"]) {
    $(id).querySelector('[value="restormer"]').disabled = !enabled;
    if (!enabled && $(id).value === "restormer") $(id).value = "photo";
  }
  if (!enabled) $("download-raw").classList.add("hidden");
}

function renderStep2(data) {
  $("step2-results").classList.remove("hidden");
  $("cap-s2-baseline").textContent =
    data.baseline_method === "bilateral" ? "2. Baseline cổ điển (Bilateral Filter)" : "2. Baseline cổ điển (Non-Local Means)";

  $("img-s2-degraded").src = data.degraded_url;
  $("img-s2-baseline").src = data.baseline_url;
  $("img-s2-deep").src = data.deep_url;
  $("restore-stale").classList.add("hidden");
  $("img-s2-photo").src = data.photo_url;
  $("download-photo").href = data.photo_url;
  const lift = data.photo_info.applied_shadows;
  const hasRestormer = Boolean(data.restormer_url);
  setRestormerResults(hasRestormer);
  const glare = data.photo_info.glare || { status: "off" };
  const applied = glare.status === "applied";
  const messages = {
    applied: `Đã áp dụng bộ lọc · Quầng ${glare.halo}/100 · Vệt ${glare.streak}/100. Đây là cường độ lọc. Mở thanh trượt để kiểm tra kết quả.`,
    weak: "Không đủ tín hiệu để hiệu chỉnh. Ảnh vẫn giữ kết quả khử nhiễu và nâng sáng.",
    bright: "Không thấy vùng sáng mạnh, đã bỏ qua giảm lóa.",
    off: "",
  };
  $("glare-result").textContent = messages[glare.status];
  $("wipe-left").querySelector('[value="before_glare"]').disabled = !applied;
  $("wipe-left").value = applied && !hasRestormer ? "before_glare" : "degraded";
  if (applied && !hasRestormer) $("wipe-source").value = "photo";
  const restormerLabel = "Restormer" + (lift ? " + nâng sáng" : "") + (applied ? " + giảm lóa" : "");
  if (hasRestormer) {
    $("img-s2-restormer").src = data.restormer_url;
    $("restormer-title").textContent = "5. " + restormerLabel;
    $("download-restormer").href = data.restormer_url;
    $("download-raw").href = data.restormer_raw_url;
    $("download-raw").classList.toggle("hidden", !lift && !applied);
    $("wipe-source").value = "restormer";
    for (const id of ["wipe-source", "step2-forward-source"]) {
      $(id).querySelector('[value="restormer"]').textContent = restormerLabel;
    }
  }
  $("photo-info").textContent = `Khử nhiễu ${$("photo-strength").value}/100 · ` +
    (lift ? `Nâng sáng vùng tối ${lift}/100. Vùng cháy sáng có thể đã mất chi tiết.` : "Giữ độ sáng gốc.");
  updateWipe();

  updateRoiUI(data.roi, data.image_size, data.crops);

  const gtNote = (data.gt_alignment_note || "").trim();
  $("gt-alignment-note").textContent =
    gtNote ||
    (!data.metrics
      ? "Chế độ ảnh thực tế không kèm ảnh sạch đối chiếu (Ground Truth): đánh giá trực quan qua các phiên bản và vùng phóng to ROI đồng bộ ở trên."
      : "");
  if (data.metrics && data.error_maps) {
    $("step2-metrics-wrap").classList.remove("hidden");
    const rows = [
      { label: "Ảnh đầu vào", m: data.metrics.degraded },
      { label: `Baseline cổ điển (${data.baseline_method.toUpperCase()})`, m: data.metrics.baseline },
      { label: "DnCNN 20 lớp", m: data.metrics.deep },
      { label: "Ảnh thực tế", m: data.metrics.photo },
    ];
    if (hasRestormer) {
      rows.push({ label: restormerLabel, m: data.metrics.restormer });
      $("err-restormer").src = data.error_maps.restormer_err;
    }
    const bestPsnr = Math.max(...rows.map(row => row.m.psnr));
    $("step2-metrics-body").innerHTML = rows
      .map(
        (r) =>
          `<tr class="${r.m.psnr === bestPsnr ? "best-row" : ""}"><td>${r.label}</td><td>${r.m.psnr.toFixed(2)} dB</td><td>${r.m.ssim.toFixed(4)}</td></tr>`
      )
      .join("");
    $("err-degraded").src = data.error_maps.degraded_err;
    $("err-baseline").src = data.error_maps.baseline_err;
    $("err-photo").src = data.error_maps.photo_err;
    $("err-deep").src = data.error_maps.deep_err;
  } else {
    $("step2-metrics-wrap").classList.add("hidden");
  }
}

function updateRoiUI(roi, imgSize, crops) {
  const [x, y, w, h] = roi;
  const [imgW, imgH] = imgSize;
  $("roi-coords-label").textContent = `ROI: x=${x}, y=${y}, ${w}×${h}px`;

  const box = $("roi-box-overlay");
  box.style.left = `${(x / imgW) * 100}%`;
  box.style.top = `${(y / imgH) * 100}%`;
  box.style.width = `${(w / imgW) * 100}%`;
  box.style.height = `${(h / imgH) * 100}%`;

  $("crop-degraded").src = crops.degraded_crop;
  $("crop-baseline").src = crops.baseline_crop;
  $("crop-photo").src = crops.photo_crop;
  if (crops.restormer_crop) $("crop-restormer").src = crops.restormer_crop;
  $("crop-deep").src = crops.deep_crop;

  if (crops.clean_crop) {
    $("crop-clean-wrap").classList.remove("hidden");
    $("crop-clean").src = crops.clean_crop;
  } else {
    $("crop-clean-wrap").classList.add("hidden");
  }
}

async function handleRoiClick(ev) {
  if (!state.sessionId || !state.step2) return;
  const active = state.step2;
  const imgEl = $("img-s2-degraded");
  const rect = imgEl.getBoundingClientRect();
  if (!rect.width || !rect.height) return;

  const [imgW, imgH] = state.step2.image_size;
  const [, , roiW, roiH] = state.step2.roi;
  const clickX = ((ev.clientX - rect.left) / rect.width) * imgW;
  const clickY = ((ev.clientY - rect.top) / rect.height) * imgH;
  const newX = Math.max(0, Math.round(clickX - roiW / 2));
  const newY = Math.max(0, Math.round(clickY - roiH / 2));

  try {
    const res = await apiFetch(`/api/session/${state.sessionId}/roi`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x: newX, y: newY, w: roiW, h: roiH }),
    });
    if (active !== state.step2) return;
    active.roi = res.roi;
    active.crops = res.crops;
    updateWipe();
    updateRoiUI(res.roi, state.step2.image_size, res.crops);
  } catch (err) {
    showAlert("Lỗi cập nhật vùng ROI", err.message, "error");
  }
}

/* ======================== STEP 3: DEPTH EFFECTS ======================== */
function getStep3SourceUrl() {
  if (!state.step2) return "";
  const src = $("step2-forward-source").value;
  if (src === "photo") return state.step2.photo_url || "";
  if (src === "baseline") return state.step2.baseline_url || "";
  if (src === "restormer") return state.step2.restormer_url || "";
  return state.step2.deep_url || "";
}

function renderSubjectPins() {
  const pins = $("subject-picker-pins");
  pins.innerHTML = "";
  state.subjectPoints.forEach(([x, y, label]) => {
    const pin = document.createElement("span");
    pin.className = `subject-pin ${label === 1 ? "subject-pin-keep" : "subject-pin-omit"}`;
    pin.style.left = `${x * 100}%`;
    pin.style.top = `${y * 100}%`;
    pin.textContent = label === 1 ? "+" : "−";
    pins.appendChild(pin);
  });
}

function syncSubjectControls() {
  const modeEl = $("depth-subject-mode");
  if (!modeEl) return;
  const mode = modeEl.value;
  const depthActive = mode === "depth" || state.step3?.effective_subject_mode === "fallback";
  $("depth-thresh").disabled = !depthActive;

  const btnAuto = $("btn-auto-thresh");
  if (depthActive && typeof state.step3?.suggested_threshold === "number") {
    const val = state.step3.suggested_threshold.toFixed(2);
    btnAuto.dataset.value = val;
    btnAuto.textContent = `Gợi ý Otsu (${val})`;
    btnAuto.classList.remove("hidden");
  } else {
    btnAuto.classList.add("hidden");
  }

  const hasPoints = state.subjectPoints.length > 0;
  if (!hasPoints) state.subjectPointLabel = 1;
  const isPoints = mode === "points";
  $("subject-picker-panel").classList.toggle("hidden", !isPoints);
  if (isPoints) {
    const url = getStep3SourceUrl();
    const imgEl = $("subject-picker-img");
    if (url && imgEl.getAttribute("src") !== url) {
      imgEl.src = url;
    }
    renderSubjectPins();
  }
  $("btn-point-keep").className = `btn ${state.subjectPointLabel === 1 ? "btn-primary" : "btn-outline"} btn-xs`;
  $("btn-point-omit").className = `btn ${state.subjectPointLabel === 0 ? "btn-primary" : "btn-outline"} btn-xs`;
  $("btn-point-omit").disabled = !hasPoints;
  $("btn-point-undo").disabled = !hasPoints;
  $("btn-point-undo").textContent = `Hoàn tác (${state.subjectPoints.length}/16)`;
  $("btn-point-clear").disabled = !hasPoints;
}

function addSubjectPoint(ev, label) {
  const imgEl = $("subject-picker-img");
  const rect = imgEl.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  if (state.subjectPoints.length >= 16) {
    showAlert("Đã đạt giới hạn điểm", "MobileSAM hỗ trợ tối đa 16 điểm chọn. Hãy hoàn tác bớt điểm cũ trước khi thêm điểm mới.", "info");
    return;
  }
  if (label === 0 && state.subjectPoints.length === 0) return;
  const x = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
  const y = Math.min(1, Math.max(0, (ev.clientY - rect.top) / rect.height));
  state.subjectPoints.push([x, y, label]);
  syncSubjectControls();
  runStep3(true);
}

function resetDepthUI() {
  clearTimeout(state.depthTimer);
  state.depthVersion++;
  state.depthPending = false;
  state.step3 = null;
  state.subjectPoints = [];
  state.subjectPointLabel = 1;
  $("step3-results").classList.add("hidden");
  $("btn-goto-step4").classList.add("hidden");
  $("btn-auto-thresh").classList.add("hidden");
  $("step3-subject-note").classList.add("hidden");
  $("btn-archive-save").disabled = true;
  syncSubjectControls();
}

function runStep3(silent = false) {
  const version = ++state.depthVersion;
  const sid = state.sessionId;
  state.depthPending = true;
  $("btn-archive-save").disabled = true;
  state.depthQueue = state.depthQueue.catch(() => {}).then(() => {
    if (sid !== state.sessionId || version !== state.depthVersion) return;
    return performStep3(silent, sid, version);
  });
  return state.depthQueue;
}

async function performStep3(silent, sid, version) {
  if (!state.sessionId) return;
  const subjectMode = $("depth-subject-mode").value;
  if (subjectMode === "points" && state.subjectPoints.length === 0) {
    state.depthPending = false;
    syncSubjectControls();
    if (!silent) hideLoading();
    showAlert(
      "Chưa có điểm chọn chủ thể",
      "Hãy bấm chuột trái lên vật thể cần giữ nét trên ảnh bên dưới để MobileSAM tách chủ thể.",
      "info"
    );
    return;
  }
  if (!silent) showLoading("Đang ước lượng độ sâu (Depth-Anything-V2-Small) và áp hiệu ứng...");
  try {
    const body = {
      source: $("step2-forward-source").value,
      blur_strength: parseFloat($("depth-blur").value),
      focus_threshold: parseFloat($("depth-thresh").value),
      feather_width: parseFloat($("depth-feather").value),
      bg_desaturate: parseFloat($("depth-desat").value) / 100.0,
      invert_focus: $("depth-invert").checked,
      subject_mode: subjectMode,
      subject_points: subjectMode === "points" ? state.subjectPoints : [],
    };
    const data = await apiFetch(`/api/session/${sid}/depth`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (sid !== state.sessionId || version !== state.depthVersion) return;
    state.depthPending = false;
    state.step3 = data;
    $("step3-results").classList.remove("hidden");
    $("img-s3-effect").src = data.depth_effect_url;
    $("img-s3-depth").src = data.depth_vis_url;
    $("img-s3-mask").src = data.soft_mask_vis_url;
    $("img-s3-boundary").src = data.boundary_vis_url;
    const boundaryTitleEl = $("s3-boundary-title");
    const boundaryLegendEl = $("s3-boundary-legend");
    if (boundaryTitleEl && boundaryLegendEl) {
      if (data.effective_subject_mode === "auto" || data.effective_subject_mode === "points") {
        boundaryTitleEl.textContent = "Chủ thể được chọn & Biên đối tượng";
        boundaryLegendEl.textContent = "Sáng + viền xanh: chủ thể giữ nét · Vùng tối: hậu cảnh làm mờ";
      } else {
        boundaryTitleEl.textContent = "Vùng lấy nét theo độ sâu & Biên";
        boundaryLegendEl.textContent = "Sáng + viền xanh: vùng giữ nét · Vùng tối: hậu cảnh làm mờ";
      }
    }

    $("dl-restored").href = data.restored_url;
    $("dl-effect").href = data.depth_effect_url;
    $("dl-session-zip").href = `/api/session/${state.sessionId}/export`;

    const noteEl = $("step3-subject-note");
    if (data.subject_note) {
      noteEl.textContent = data.subject_note;
      noteEl.classList.remove("hidden");
    } else {
      noteEl.textContent = "";
      noteEl.classList.add("hidden");
    }

    $("btn-goto-step4").classList.remove("hidden");
    syncSubjectControls();
    $("btn-archive-save").disabled = false;
    if (!silent) {
      showAlert("Bước 3 hoàn tất", "Đã tạo bản đồ độ sâu, vùng chọn mềm, biên đối tượng và lưu tách biệt ảnh phục hồi + ảnh có hiệu ứng.", "success");
    }
    return data;
  } catch (err) {
    if (sid === state.sessionId && version === state.depthVersion) {
      resetDepthUI();
      showAlert("Lỗi Bước 3 (Chiều sâu)", err.message, "error", err.hint);
    }
  } finally {
    if (!silent) hideLoading();
  }
}

function scheduleDepthUpdate() {
  if (!state.step3 && !state.depthPending) return;
  state.depthVersion++;
  state.depthPending = true;
  $("btn-archive-save").disabled = true;
  clearTimeout(state.depthTimer);
  state.depthTimer = setTimeout(() => runStep3(true), 140);
}

function legacyLabel(item) {
  return item.metadata?.seeded_sample && item.metadata?.pipeline_version !== 2
    ? '<span class="legacy-label">Mẫu cũ chưa xác minh kết quả phục hồi</span>' : "";
}

/* ======================== STEP 4: ARCHIVE & SEARCH ======================== */
async function refreshArchiveGallery() {
  try {
    const data = await apiFetch("/api/archive/items");
    $("gallery-count").textContent = data.archive_count;
    $("pill-archive").textContent = `Kho ảnh: ${data.archive_count} cảnh`;
    $("index-status-text").textContent = data.archive_indexed
      ? `Chỉ mục: đồng bộ (${data.archive_count} vector)`
      : "Chỉ mục: cần dựng lại (Rebuild)";

    const grid = $("archive-gallery");
    if (!data.items || data.items.length === 0) {
      grid.innerHTML = `<p class="muted">Kho ảnh đang trống. Hãy lưu phiên hiện tại hoặc nhấn 'Nạp sẵn 4 cảnh mẫu vào kho'.</p>`;
      return;
    }
    grid.innerHTML = data.items
      .map(
        (it) => `
      <div class="gallery-card">
        <div class="gallery-thumbs">
          <img loading="lazy" decoding="async" src="${it.restored_url}" alt="Phục hồi" title="Ảnh đã phục hồi" />
          <img loading="lazy" decoding="async" src="${it.depth_effect_url}" alt="Hiệu ứng" title="Ảnh hiệu ứng chiều sâu" />
        </div>
        <strong>${escapeHtml(it.title)}</strong>
        ${legacyLabel(it)}
        <span class="muted">Chỉ mục từ: ${it.index_source === "restored" ? "Ảnh phục hồi" : "Ảnh hiệu ứng"}</span>
      </div>`
      )
      .join("");
  } catch (err) {
    showAlert("Lỗi tải bộ sưu tập", err.message, "error");
  }
}

async function handleSaveToArchive(ev) {
  ev.preventDefault();
  if (!state.sessionId || !state.step3 || state.depthPending) return;
  showLoading("Đang lập chỉ mục vector (Multilingual-SigLIP) và lưu vào bộ sưu tập...");
  try {
    const res = await apiFetch("/api/archive/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        title: $("archive-title").value.trim(),
        index_source: $("archive-index-source").value,
      }),
    });
    state.lastArchivedId = res.item.item_id;
    showAlert("Đã lưu vào Bộ sưu tập", `Cảnh "${res.item.title}" đã được lưu và lập chỉ mục tìm kiếm.`, "success");
    await refreshArchiveGallery();
  } catch (err) {
    showAlert("Không thể lưu bộ sưu tập", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

async function handleSeedRealPhotos() {
  showLoading("Đang nạp kho ảnh thực tế (18 cảnh) và lập chỉ mục SigLIP...");
  try {
    const res = await apiFetch("/api/archive/seed-real-photos", { method: "POST" });
    showAlert(
      "Đã nạp kho ảnh thực tế",
      `Đã thêm ${res.added_ids.length} cảnh thực tế, bỏ qua ${res.skipped_ids.length} cảnh đã có. Kho hiện có ${res.archive_count} cảnh.`,
      "success"
    );
    await refreshArchiveGallery();
  } catch (err) {
    showAlert("Lỗi nạp kho ảnh thực tế", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

async function handleSeedSamples() {
  showLoading("Đang nạp và lập chỉ mục 4 cảnh mẫu vào bộ sưu tập...");
  try {
    const res = await apiFetch("/api/archive/seed-samples", { method: "POST" });
    showAlert(
      "Đã nạp cảnh mẫu",
      `Đã thêm ${res.added_ids.length} cảnh qua phục hồi, bỏ qua ${res.skipped_ids.length} cảnh đã có. Kho có ${res.archive_count} cảnh. ${res.legacy_ids.length ? "Có mẫu cũ chưa xác minh, xem nhãn trong kho." : ""}`,
      "success"
    );
    await refreshArchiveGallery();
  } catch (err) {
    showAlert("Lỗi nạp cảnh mẫu", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

async function handleSearch(ev = null, { rethrow = false } = {}) {
  if (ev) ev.preventDefault();
  hideAlert();
  const query = $("search-query").value;
  $("search-results-wrap").replaceChildren();
  showLoading("Đang mã hóa câu mô tả và tìm kiếm ngữ nghĩa...");
  try {
    const data = await apiFetch("/api/archive/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 8 }),
    });
    const wrap = $("search-results-wrap");
    if (!data.results || data.results.length === 0) {
      wrap.innerHTML = `<p class="muted">Kho ảnh hiện chưa có cảnh nào. Hãy lưu phiên hiện tại hoặc nhấn 'Nạp kho ảnh thực tế (18 cảnh)' / 'Nạp sẵn 4 cảnh mẫu vào kho'.</p>`;
      return data;
    }
    wrap.innerHTML = data.results
      .map(
        (hit, idx) => `
      <div class="hit-card ${hit.item.item_id === state.lastArchivedId ? "hit-new" : ""}">
        <div class="hit-thumb">
          <img src="${hit.item.restored_url}" alt="Ảnh phục hồi" />
          <span>Ảnh phục hồi</span>
        </div>
        <div class="hit-thumb">
          <img src="${hit.item.depth_effect_url}" alt="Ảnh hiệu ứng" />
          <span>Hiệu ứng chiều sâu</span>
        </div>
        <div>
          <strong>#${idx + 1} · ${escapeHtml(hit.item.title)}</strong>
          ${hit.item.item_id === state.lastArchivedId ? '<span class="muted">Cảnh vừa lưu</span>' : ""}
          ${legacyLabel(hit.item)}
          <div class="score-bar-track"><div class="score-bar-fill" style="width:${hit.match_score}%"></div></div>
          <div class="muted">
            Điểm tương đồng (Cosine): <strong>${hit.cosine_similarity.toFixed(4)}</strong>
            · Điểm quy đổi: <strong>${hit.match_score.toFixed(1)}/100</strong>
            · Lập chỉ mục: ${hit.item.index_source === "restored" ? "Ảnh phục hồi" : "Ảnh hiệu ứng"}
          </div>
        </div>
      </div>`
      )
      .join("");
    return data;
  } catch (err) {
    showAlert("Lỗi tìm kiếm ngữ nghĩa", err.message, "error", err.hint);
    if (err.code === "empty_query") $("search-query").focus();
    if (rethrow) throw err;
    return null;
  } finally {
    hideLoading();
  }
}

async function downloadZip(ev) {
  ev.preventDefault();
  try {
    const response = await fetch(ev.currentTarget.href);
    if (!response.ok) {
      const error = await response.json();
      showAlert("Không thể xuất ZIP", error.message || `HTTP ${response.status}`, "error", error.hint);
      return;
    }
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = response.headers.get("content-disposition")?.match(/filename="([^"]+)"/)?.[1] || "studio.zip";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    showAlert("Không thể tải ZIP", err.message, "error");
  }
}

function resetAlignmentControls() {
  $("detector-select").value = "sift";
  $("ratio-input").value = "0.75";
  $("ratio-val").textContent = "0.75";
  $("ransac-input").value = "4.0";
  $("ransac-val").textContent = "4.0";
}

function resetProcessingControls() {
  $("use-restormer").checked = false;
  setRestormerResults(false);
  $("restore-stale").classList.add("hidden");
  $("wipe-source").value = "deep";
  $("wipe-zoom").value = "0";
  $("photo-mode").value = "auto";
  $("glare-mode").value = "off";
  $("halo-strength-val").textContent = $("halo-strength").value = "80";
  $("streak-strength-val").textContent = $("streak-strength").value = "95";
  syncGlareControls();
  $("shadow-lift").disabled = false;
  $("photo-strength-val").textContent = $("photo-strength").value = "55";
  $("shadow-lift-val").textContent = $("shadow-lift").value = "65";
  $("wipe-position").value = "50";
  $("restore-wipe").style.setProperty("--split", "50%");
  $("baseline-method").value = "nlm";
  $("baseline-strength").value = "10";
  $("baseline-strength-val").textContent = "10";
  $("synthetic-sigma").value = "0";
  $("synthetic-sigma-val").textContent = "0";
  $("step2-forward-source").value = "deep";

  $("depth-subject-mode").value = "depth";
  state.subjectPoints = [];
  state.subjectPointLabel = 1;
  $("depth-blur").value = "16";
  $("depth-blur-val").textContent = "16";
  $("depth-thresh").value = "0.50";
  $("depth-thresh-val").textContent = "0.50";
  $("depth-feather").value = "0.18";
  $("depth-feather-val").textContent = "0.18";
  $("depth-desat").value = "15";
  $("depth-desat-val").textContent = "15%";
  $("depth-invert").checked = false;
  syncSubjectControls();
}

async function runAstronautDemo() {
  const button = $("btn-demo-astronaut");
  button.disabled = true;
  let demoSucceeded = false;
  try {
    hideAlert();
    resetAlignmentControls();
    resetProcessingControls();
    $("demo-progress").textContent = "Bước 1/4 — căn chỉnh";
    switchStep(1);
    const form = new FormData();
    form.append("sample_id", "astronaut_3view");
    form.append("detector", $("detector-select").value);
    form.append("ratio_thresh", $("ratio-input").value);
    form.append("ransac_thresh", $("ransac-input").value);
    const first = await runStep1(form, "Đang chạy demo...");
    if (!first || !first.ready_for_restore) return;

    $("demo-progress").textContent = "Bước 2/4 — phục hồi";
    switchStep(2);
    if (!(await runStep2())) return;

    $("demo-progress").textContent = "Bước 3/4 — chiều sâu";
    switchStep(3);
    if (!(await runStep3())) return;

    $("demo-progress").textContent = "Bước 4/4 — lưu và tìm kiếm";
    showLoading("Đang lưu cảnh demo và tìm kiếm...");
    switchStep(4);
    const added = await apiFetch("/api/archive/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId, index_source: "restored" }),
    });
    state.lastArchivedId = added.item.item_id;
    await refreshArchiveGallery();
    $("search-query").value = "nữ phi hành gia mặc đồ cam";
    const searchRes = await handleSearch(null, { rethrow: true });
    if (!searchRes) return;

    demoSucceeded = true;
    $("demo-progress").textContent = `Đã lưu cảnh ${added.item.item_id}. Xem thứ hạng và điểm tìm kiếm bên dưới.`;
  } catch (err) {
    showAlert("Demo dừng tại bước hiện tại", err.message, "error", err.hint);
  } finally {
    button.disabled = false;
    hideLoading();
    if (!demoSucceeded) {
      $("demo-progress").textContent = "Demo dừng do lỗi. Xem thông báo và chạy lại bước hiện tại.";
    }
  }
}

async function handleRebuildIndex() {
  showLoading("Đang dựng lại toàn bộ chỉ mục vector từ ảnh trên ổ đĩa...");
  try {
    const res = await apiFetch("/api/archive/rebuild", { method: "POST" });
    showAlert("Dựng lại chỉ mục thành công", res.message, "success");
    await refreshArchiveGallery();
  } catch (err) {
    showAlert("Lỗi dựng lại chỉ mục", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

async function handleImportZip(ev) {
  const file = ev.target.files?.[0];
  if (!file) return;
  showLoading("Đang giải nén an toàn và dựng lại chỉ mục tìm kiếm...");
  try {
    const fd = new FormData();
    fd.append("file", file);
    const res = await apiFetch("/api/archive/import", { method: "POST", body: fd });
    showAlert(
      "Nhập bộ sưu tập thành công",
      `Đã nhập ${res.imported_count} cảnh và dựng lại chỉ mục cho tổng cộng ${res.total_items} cảnh.`,
      "success"
    );
    await refreshArchiveGallery();
  } catch (err) {
    showAlert("Lỗi nhập tệp ZIP", err.message, "error", err.hint);
  } finally {
    ev.target.value = "";
    hideLoading();
  }
}

/* ======================== EVENT BINDINGS ======================== */
document.addEventListener("DOMContentLoaded", () => {
  $("btn-demo-astronaut").addEventListener("click", runAstronautDemo);
  $("btn-export-archive").addEventListener("click", downloadZip);
  $("dl-session-zip").addEventListener("click", downloadZip);
  $("step2-forward-source").addEventListener("change", () => {
    resetDepthUI();
    if (state.step2) runStep3();
  });
  $("alert-close").addEventListener("click", hideAlert);

  for (let i = 1; i <= 4; i++) {
    $(`tab-step-${i}`).addEventListener("click", () => switchStep(i));
  }

  $("reset-alignment").addEventListener("click", resetAlignmentControls);
  $("wipe-position").addEventListener("input", (e) => {
    $("restore-wipe").style.setProperty("--split", e.target.value + "%");
  });
  $("input-files").addEventListener("change", (e) => {
    $("input-clean-gt").value = "";
    const files = Array.from(e.target.files || []);
    const ref = files.length === 3 ? 1 : 0;
    $("file-count-hint").textContent = files.length > 3 ? "Chỉ chọn 1–3 ảnh cho mỗi cảnh." :
      files.map((f, i) => f.name + (files.length > 1 && i === ref ? " (mốc)" : "")).join(" → ") || "Chưa chọn tệp nào.";
  });

  $("ratio-input").addEventListener("input", (e) => ($("ratio-val").textContent = parseFloat(e.target.value).toFixed(2)));
  $("ransac-input").addEventListener("input", (e) => ($("ransac-val").textContent = parseFloat(e.target.value).toFixed(1)));

  $("depth-blur").addEventListener("input", (e) => {
    $("depth-blur-val").textContent = e.target.value;
    scheduleDepthUpdate();
  });
  $("depth-thresh").addEventListener("input", (e) => {
    $("depth-thresh-val").textContent = parseFloat(e.target.value).toFixed(2);
    scheduleDepthUpdate();
  });
  $("btn-auto-thresh").addEventListener("click", () => {
    const val = $("btn-auto-thresh").dataset.value;
    if (!val) return;
    $("depth-thresh").value = val;
    $("depth-thresh-val").textContent = parseFloat(val).toFixed(2);
    runStep3(true);
  });
  $("depth-feather").addEventListener("input", (e) => {
    $("depth-feather-val").textContent = parseFloat(e.target.value).toFixed(2);
    scheduleDepthUpdate();
  });
  $("depth-desat").addEventListener("input", (e) => {
    $("depth-desat-val").textContent = `${e.target.value}%`;
    scheduleDepthUpdate();
  });
  $("depth-invert").addEventListener("change", () => scheduleDepthUpdate());
  $("depth-subject-mode").addEventListener("change", () => {
    syncSubjectControls();
    if (state.step2 && ($("depth-subject-mode").value !== "points" || state.subjectPoints.length > 0)) {
      runStep3(false);
    }
  });
  $("btn-point-keep").addEventListener("click", () => {
    state.subjectPointLabel = 1;
    syncSubjectControls();
  });
  $("btn-point-omit").addEventListener("click", () => {
    if (state.subjectPoints.length === 0) return;
    state.subjectPointLabel = 0;
    syncSubjectControls();
  });
  $("btn-point-undo").addEventListener("click", () => {
    if (state.subjectPoints.length === 0) return;
    state.subjectPoints.pop();
    syncSubjectControls();
    if (state.subjectPoints.length > 0) runStep3(true);
  });
  $("btn-point-clear").addEventListener("click", () => {
    state.subjectPoints = [];
    state.subjectPointLabel = 1;
    syncSubjectControls();
  });
  $("subject-picker-img").addEventListener("click", (ev) => {
    addSubjectPoint(ev, state.subjectPointLabel);
  });
  $("subject-picker-img").addEventListener("contextmenu", (ev) => {
    ev.preventDefault();
    addSubjectPoint(ev, 0);
  });

  $("upload-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const files = $("input-files").files;
    if (!files || files.length < 1 || files.length > 3) {
      showAlert("Số lượng ảnh không hợp lệ", "Vui lòng chọn từ 1 đến 3 ảnh đầu vào (hoặc chọn 1 bộ mẫu ở trên).", "error");
      return;
    }
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    const gt = $("input-clean-gt").files?.[0];
    if (gt) fd.append("clean_gt", gt);
    fd.append("detector", $("detector-select").value);
    fd.append("ratio_thresh", $("ratio-input").value);
    fd.append("ransac_thresh", $("ransac-input").value);
    await runStep1(fd, "Đang căn chỉnh và ghép ảnh...");
  });

  document.querySelectorAll("#step1-visual-tabs .vtab").forEach((btn) => {
    btn.addEventListener("click", () => selectStep1Visual(btn.dataset.target));
  });

  $("btn-use-reference").addEventListener("click", handleUseReference);
  $("btn-goto-step2").addEventListener("click", async () => {
    switchStep(2);
    if (!state.step2) await runStep2();
  });
  for (const id of ["glare-mode", "halo-strength", "streak-strength", "use-restormer", "photo-mode", "photo-strength", "shadow-lift", "baseline-method", "baseline-strength", "synthetic-sigma"]) {
    $(id).addEventListener("input", () => {
      if ($(id + "-val")) $(id + "-val").textContent = $(id).value;
      syncGlareControls();
      $("shadow-lift").disabled = $("photo-mode").value === "denoise";
      if (!$("use-restormer").checked) setRestormerResults(false);
      markRestoreStale();
    });
  }
  $("wipe-left").addEventListener("change", updateWipe);
  $("wipe-source").addEventListener("change", () => {
    if ($("wipe-source").value !== "photo") $("wipe-left").value = "degraded";
    updateWipe();
  });
  $("wipe-zoom").addEventListener("change", updateWipe);
  $("btn-run-step2").addEventListener("click", runStep2);
  $("roi-click-target").addEventListener("click", handleRoiClick);
  $("btn-goto-step3").addEventListener("click", async () => {
    switchStep(3);
    if (!state.step3) await runStep3(false);
  });
  $("btn-run-step3").addEventListener("click", () => runStep3(false));
  $("btn-goto-step4").addEventListener("click", async () => {
    switchStep(4);
    await refreshArchiveGallery();
  });

  $("archive-add-form").addEventListener("submit", handleSaveToArchive);
  $("btn-seed-real-photos").addEventListener("click", handleSeedRealPhotos);
  $("btn-seed-samples").addEventListener("click", handleSeedSamples);
  $("search-form").addEventListener("submit", handleSearch);
  $("btn-rebuild-index").addEventListener("click", handleRebuildIndex);
  $("input-import-zip").addEventListener("change", handleImportZip);

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("search-query").value = chip.dataset.q;
      handleSearch();
    });
  });

  refreshStatus();
  refreshArchiveGallery();
});
