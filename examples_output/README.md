# Bộ minh họa

[real_photos/summary.md](real_photos/summary.md) ghi kết quả bảy ảnh nhóm 204 cung cấp. Nhập [real_photos/collection.zip](real_photos/collection.zip) vào kho trống để thử năm cảnh. [Ảnh đối chiếu thủ công](real_photos/desk_manual.png) không tham gia tìm kiếm. Xem [quy trình](../data/real_photos/README.md).

`verified/` chứa kết quả mới tạo bằng ba model thật trên CPU, cùng ảnh chụp thao tác trình duyệt và gói kho 4 cảnh. Các tệp JSON lưu số đo và thứ hạng thật. Xem `verified/rebuild_check.json` để kiểm việc tạo kho mới, import, xóa NPZ trong thư mục tạm rồi dựng lại giữ nguyên thứ hạng vi/en.

`astronaut_3view/` tại thư mục gốc này là bộ cũ, được giữ đối chiếu. Bản mới tại `verified/astronaut_3view/` có raw/filtered/inlier, warp, mask, ba ảnh phục hồi, ba ROI, ba heatmap, GT đã warp, depth, alpha, boundary và hai mức bokeh. `report.json` lưu tham số và metrics, `session.zip` lưu kết quả phiên.

Trong `verified/error_different_scenes/rejected.json`, lý do là chỉ có 3 cặp điểm qua Lowe trong khi cần tối thiểu 12. Trước khi chọn tham chiếu, restore trả `alignment_rejected`, xem `blocked.json`. Bấm nút tiếp tục bằng tham chiếu sẽ trả `fallback.json`, ảnh degraded sau đó trùng ảnh tham chiếu. Truy vấn khoảng trắng trả `empty_query.json`, UI cho phép nhập lại.

`ui_missing_model_simulated.png` được tạo bằng phản hồi HTTP 503 giả lập trong Playwright. Đây là minh chứng xử lý thông báo và hướng dẫn tải weights. Các test loader mô phỏng file thiếu, hỏng, mất mạng và CUDA OOM bằng monkeypatch, giữ nguyên weights thật.

[Video](../docs/demo.mp4) ghi hình Chromium, không có âm thanh. Kho ban đầu rỗng, sau đó nhận một cảnh phi hành gia từ demo và bốn cảnh từ `verified/collection.zip`. Video minh họa bộ mẫu. Phần ảnh tự chụp nằm riêng ở trang 9–10 của báo cáo và slide 10–12.
