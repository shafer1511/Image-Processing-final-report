# Bảy ảnh tự chụp của nhóm 204

[Manifest](manifest.json) liệt kê các tệp PNG, thứ tự ghép và hai câu mô tả đặt trước khi chạy cho mỗi cảnh. Mỗi cặp gồm tiếng Việt rồi tiếng Anh. Bốn ảnh đơn là bốn cảnh độc lập. Chỉ ba tệp `bottle_laptop` có chung cảnh để ghép.

| Thư mục | Tệp PNG | Kích thước | Nội dung kiểm tra |
|---|---|---|---|
| `desk_3view` | `bottle_laptop01`, `02`, `03` | 720 × 540 mỗi ảnh | Căn trái và phải theo ảnh giữa, kiểm tra đường nối và chữ trên màn hình |
| `subject_depth_1view` | `meeting_room` | 960 × 1280 | Ghế, bàn họp và vật cản gần máy |
| `window_1view` | `sunset_window` | 960 × 1280 | Khung cửa và nhà phía xa |
| `outdoor_1view` | `bridge_reflection` | 1280 × 960 | Dây cầu và ánh sáng trên mặt sông |
| `lowlight_1view` | `red_light_wet_road` | 960 × 1280 | Chi tiết giàn kim loại và nhiễu ở vùng tối |

Nhóm dùng `studio.image_io.load_rgb_image` để xoay theo EXIF và thu nhỏ theo tỷ lệ. Cạnh dài 720 px giúp giảm bộ nhớ cho khung ghép. Bốn ảnh đơn dùng 1280 px. Các tệp PNG lưu lại bằng `save_rgb_image` không mang EXIF gốc. Bản nộp chỉ chứa bảy đầu vào đã chọn và minh chứng liên quan.

## Chạy lại từ thư mục gốc

Cài các thư viện và tải trọng số theo [README](../../README.md) trước khi bật chế độ ngoại tuyến. Dùng môi trường Python đã kích hoạt.

```powershell
$env:PYTHONUTF8="1"; $env:HF_HUB_OFFLINE="1"; $env:HF_HOME="$PWD\models_cache\huggingface"
$env:STUDIO_RUNTIME_DIR="$PWD\.demo_runtime\real_photos"
python -m scripts.evaluate_real_photos --check-empty
python -m scripts.evaluate_real_photos
python -m scripts.desk_panorama
```

Lệnh đánh giá dựng lại kho riêng ở `examples_output/real_photos/archive/`. Dùng `--output .demo_runtime/lan_moi` để lưu một lượt khác mà vẫn giữ kết quả trước. Các tệp [summary.md](../../examples_output/real_photos/summary.md) và [evaluation_summary.json](../../examples_output/real_photos/evaluation_summary.json) ghi thông số, thời gian, vùng chi tiết và thứ hạng. Bản nộp có các hình đã chọn cho báo cáo. Chạy lại lệnh để xuất toàn bộ ảnh trung gian.

- Bước 1 dùng SIFT và RANSAC. Khung ghép 1479 × 510 px được chấp nhận với 140/291 inlier, chồng lấp tối thiểu 50,26%. Sau kiểm tra hình học, thuật toán phát hiện nhiều lớp dịch chuyển và ghép ngang ở tỉ lệ gốc. Đường nối còn thấy nhẹ trên nền. Bốn ảnh đơn đi thẳng đến bước phục hồi.
- Bước 2 dùng cùng tọa độ ROI khi so ảnh đầu vào, Bilateral, NLM và DnCNN. Không thêm nhiễu, không có ảnh sạch nên `metrics` bằng `null`. Hai bộ lọc cổ điển và DnCNN dùng cùng đầu vào. DnCNN chỉ chạy một lần cho mỗi cảnh.
- Bước 3 dùng DnCNN, mức mờ 16, ngưỡng 0,50 và độ rộng chuyển tiếp 0,18. `focus_fraction` là tỷ lệ pixel có mặt nạ mềm từ 0,5 trên toàn khung. Chỉ số này mô tả diện tích được giữ nét. Cần kiểm tra hình biên để biết mặt nạ có chọn đúng chủ thể hay không.
- Bước 4 lập chỉ mục từ `restored.png` của DnCNN. Nhập [collection.zip](../../examples_output/real_photos/collection.zip) vào kho trống để tìm trên đúng năm cảnh. Cả 5 câu tiếng Việt và 5 câu tiếng Anh có cảnh đích ở hạng 1. Bộ câu hỏi nhỏ, không dùng để suy rộng độ chính xác.

Lệnh `scripts.desk_panorama` chỉ tạo [desk_manual.png](../../examples_output/real_photos/desk_manual.png) để so sánh với [kết quả tự động](../../examples_output/real_photos/desk_3view/step1_merged.png). Các điểm điều khiển chọn riêng cho ba ảnh này giúp đặt đường nối dọc viền laptop. Bản này cắt mép và có biến dạng cục bộ. Kết quả đánh giá, kho và demo tự động đều độc lập với bản ghép thủ công.

## Thử bộ ảnh khác

Tạo thư mục riêng và gọi `python -m scripts.evaluate_real_photos --input du_lieu_moi --output ket_qua_moi`. Dùng [manifest.template.json](manifest.template.json) làm mẫu tùy chỉnh. Nếu không khai báo manifest, mỗi thư mục con chứa 1–3 ảnh sẽ được coi là một cảnh. Chỉ nhóm các ảnh cùng cảnh, có phần chồng lấp. Có thể thêm `--allow-reference-fallback` để tiếp tục với ảnh tham chiếu khi bị từ chối.

Khai báo `clean_gt` nếu có ảnh sạch cùng cảnh, hoặc dùng `--synthetic-sigma 22` cho một thí nghiệm riêng trên ảnh sạch. Chỉ tính PSNR và SSIM nếu căn chỉnh được ảnh đối chiếu. Ảnh sạch không thay thế đầu ra DnCNN.
