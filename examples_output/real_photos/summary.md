# Báo cáo Đánh giá Ảnh Thực tế (Real-Photo Pipeline)

- **Thời điểm chạy (UTC):** `2026-12-20T16:38:06.962241+00:00`
- **Thư mục đầu vào:** `data/real_photos`
- **Thư mục đầu ra:** `examples_output/real_photos`
- **Thiết bị:** `CPU (Fallback)` (`cpu`)
- **Tham số:** baseline=`nlm` (strength=10.0), synthetic_sigma=`0.0`, blur_strength=`16.0`, allow_reference_fallback=`False`
- **Tổng số cảnh xử lý:** 5 (thành công vào kho: 5, bị từ chối ở Bước 1: 0)

## 1. Bước 1 — Căn chỉnh & Ghép ảnh

| Cảnh | Số ảnh | Trạng thái | Fallback | Raw | Filtered | Inliers | Inlier Ratio | Overlap | Thời gian (ms) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `desk_3view` | 3 | `accepted` | Không | 2841 | 291 | 140 | 0.4811 | 0.5026 | 1171.65 |
| `subject_depth_1view` | 1 | `single_passthrough` | Không | — | — | — | — | — | 2.72 |
| `window_1view` | 1 | `single_passthrough` | Không | — | — | — | — | — | 1.94 |
| `outdoor_1view` | 1 | `single_passthrough` | Không | — | — | — | — | — | 2.95 |
| `lowlight_1view` | 1 | `single_passthrough` | Không | — | — | — | — | — | 2.22 |

## 2. Bước 2 — Phục hồi ảnh (Degraded vs Bilateral vs NLM vs DnCNN)

| Cảnh | Có GT / Synthetic | Degraded (PSNR / SSIM) | Bilateral (PSNR / SSIM) | NLM (PSNR / SSIM) | DnCNN (PSNR / SSIM) | Thời gian (ms) |
| --- | --- | --- | --- | --- | --- | ---: |
| `desk_3view` | Không (trực quan) | N/A | N/A | N/A | N/A | 23387.18 |
| `subject_depth_1view` | Không (trực quan) | N/A | N/A | N/A | N/A | 15192.75 |
| `window_1view` | Không (trực quan) | N/A | N/A | N/A | N/A | 14863.67 |
| `outdoor_1view` | Không (trực quan) | N/A | N/A | N/A | N/A | 14194.80 |
| `lowlight_1view` | Không (trực quan) | N/A | N/A | N/A | N/A | 14029.64 |

## 3. Bước 3 — Ước lượng Độ sâu & Hiệu ứng Bokeh

| Cảnh | Nguồn ảnh | Blur Strength | Diện tích mask ≥ 0,5 | Depth (ms) | Bokeh (ms) | Tổng Bước 3 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `desk_3view` | `deep` | 16.0 | 53.7% | 11606.51 | 365.98 | 11972.49 |
| `subject_depth_1view` | `deep` | 16.0 | 5.6% | 958.15 | 269.35 | 1227.50 |
| `window_1view` | `deep` | 16.0 | 36.3% | 1005.92 | 289.64 | 1295.56 |
| `outdoor_1view` | `deep` | 16.0 | 15.9% | 944.96 | 240.84 | 1185.80 |
| `lowlight_1view` | `deep` | 16.0 | 17.4% | 987.36 | 247.86 | 1235.22 |

## 4. Bước 4 — Lưu trữ & Tìm kiếm Ngữ nghĩa

- **Mô hình embedding:** `google/siglip-base-patch16-256-multilingual`
- **Số mục trong kho:** 5
- **Gói xuất di động:** `examples_output/real_photos/collection.zip`
**Đúng hạng 1** · 10/10 truy vấn.

| Truy vấn | Cảnh kỳ vọng | Top-1 trả về | Cosine | Match Score | Đúng Top-1 |
| --- | --- | --- | ---: | ---: | --- |
| máy tính xách tay và các chai nước trên bàn gỗ | `desk_3view` | `desk_3view` | 0.1061 | 52.0 | Đúng |
| a laptop and water bottles on a wooden table | `desk_3view` | `desk_3view` | 0.1015 | 50.5 | Đúng |
| phòng họp có bàn dài và nhiều ghế đen | `subject_depth_1view` | `subject_depth_1view` | 0.0856 | 45.2 | Đúng |
| a meeting room with a long table and black chairs | `subject_depth_1view` | `subject_depth_1view` | 0.0895 | 46.5 | Đúng |
| nhìn qua cửa sổ thấy các tòa nhà lúc hoàng hôn | `window_1view` | `window_1view` | 0.1481 | 66.0 | Đúng |
| buildings at sunset seen through a window | `window_1view` | `window_1view` | 0.1337 | 61.2 | Đúng |
| cây cầu sáng đèn phản chiếu trên sông vào ban đêm | `outdoor_1view` | `outdoor_1view` | 0.1189 | 56.3 | Đúng |
| a brightly lit bridge reflected in the river at night | `outdoor_1view` | `outdoor_1view` | 0.1269 | 59.0 | Đúng |
| đèn giao thông màu đỏ trên đường ướt ban đêm | `lowlight_1view` | `lowlight_1view` | 0.1269 | 59.0 | Đúng |
| a red traffic light over a wet road at night | `lowlight_1view` | `lowlight_1view` | 0.1115 | 53.8 | Đúng |
