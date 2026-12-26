# Intelligent Media Restoration & Semantic Archiving Studio

Đồ án cuối kỳ **Nhập môn Xử lý Ảnh và Video**, nhóm **204**. Ứng dụng web nhận 1–3 ảnh, căn chỉnh và ghép cảnh, khử nhiễu, tạo hiệu ứng theo độ sâu rồi tìm lại ảnh bằng câu mô tả tiếng Việt hoặc tiếng Anh.

[Báo cáo PDF](docs/report.pdf) · [Slides PDF](docs/slides.pdf) · [Video demo](docs/demo.mp4) · [Đặc tả](docs/SPEC.md) · [Kết quả kiểm chứng](docs/verification.json)

![Tìm kiếm nhiều cảnh trên giao diện web](examples_output/verified/astronaut_3view/ui_search.png)

## 1. Chuẩn bị

Hướng dẫn chính dùng **Windows và PowerShell** (kèm script `setup.sh` / `start.sh` cho **macOS và Linux**). Dự án đã được kiểm thử trên Windows với **Python 3.12**, PyTorch 2.7.1 bản CPU và Chromium.

| Yêu cầu | Khuyến nghị | Ghi chú |
|---|---|---|
| **CPU / GPU (VGA)** | **CPU đa nhân phổ thông** (không bắt buộc VGA/GPU rời) | Chạy đầy đủ trên CPU (PyTorch bản CPU); nếu máy có GPU NVIDIA hỗ trợ CUDA sẽ tự tăng tốc FP16 và tự fallback về CPU khi thiếu VRAM |
| **Python** | **Python 3.12.x** | Tránh Python 3.13/3.14 hoặc ≤ 3.9 để không thiếu wheel `torch==2.7.1` / `numpy==2.2.6` |
| **RAM** | Tối thiểu **8 GB** (khuyến nghị **16 GB**) | 8 GB đủ chạy 3 model chính (nên đóng bớt tab/ứng dụng nặng); 16 GB chạy thoải mái hơn khi bật thêm Restormer, Flare7K++, IS-Net và MobileSAM |
| **Ổ cứng trống** | Khoảng **~4 GB** | `.venv` ~1,5–2 GB, 3 model chính ~1,2 GB, các model tùy chọn (`--restormer`, `--flare`, `--subject`) ~400 MB |
| **Mạng** | Cần Internet lần đầu | Tải thư viện và model; sau đó chạy **100% ngoại tuyến** |
| **Hệ điều hành** | Windows / macOS / Linux | Windows dùng `setup.cmd` / `start.cmd`; macOS & Linux dùng `bash setup.sh` / `bash start.sh` |

Các lệnh PowerShell dưới đây gọi trực tiếp Python trong môi trường ảo, vì vậy không cần chạy `Activate.ps1`. Chạy từng khối lệnh trong cùng cửa sổ PowerShell và chờ lệnh hiện tại hoàn tất trước khi sang bước tiếp theo.

## 2. Cài lần đầu trên máy mới

### Bước 1 — Lấy source

```powershell
git clone https://github.com/shafer1511/Image-Processing-final-report.git
Set-Location Image-Processing-final-report
python --version
```

Lệnh cuối cần hiển thị Python **3.12.x**. Nếu chưa có Python, cài Python 3.12 và chọn thêm Python vào PATH, rồi mở lại PowerShell. Nếu đã có thư mục dự án trên máy, dùng `Set-Location` vào thư mục chứa README này và bỏ qua lệnh clone.

### Bước 2 — Tạo môi trường và cài thư viện

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Kết quả mong đợi của lệnh cuối là `No broken requirements found.` Lệnh cài PyTorch chọn bản CPU để tái lập môi trường nhóm đã dùng. Cài đủ `requirements.txt` trước khi khởi động web.

### Bước 3 — Tải và kiểm tra ba model

Giữ kết nối Internet trong bước này. Lệnh tải có thể mất vài phút tùy tốc độ mạng.

```powershell
$env:PYTHONUTF8="1"
$env:HF_HOME="$PWD\models_cache\huggingface"
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe scripts/download_models.py
```

Chờ thông báo `All 3 pretrained models downloaded and verified successfully.` Script kiểm tra kiến trúc trọng số DnCNN và nạp thử hai model Hugging Face.

| Thành phần | Model | Vị trí lưu |
|---|---|---|
| Khử nhiễu | Color Blind DnCNN 20 lớp, `cszn/KAIR` | `models_cache/dncnn_color_blind.pth` |
| Độ sâu | `depth-anything/Depth-Anything-V2-Small-hf` | `models_cache/huggingface/` |
| Ảnh và văn bản | `google/siglip-base-patch16-256-multilingual` | `models_cache/huggingface/` |

**Restormer cho ảnh thật (tùy chọn)** dùng [trọng số Real Denoising của tác giả](https://github.com/swz30/Restormer/releases/tag/v1.0) huấn luyện trên SIDD. Khi có Internet, chạy riêng lệnh sau để tải khoảng 100 MiB. Máy có sẵn tệp hợp lệ có thể chạy lại lệnh khi offline để kiểm tra.

```powershell
.\.venv\Scripts\python.exe -m scripts.download_models --restormer
```

Chương trình xác minh SHA-256 và kiến trúc trước khi lưu vào `models_cache/real_denoising.pth`. Nạp lại trang để bật ô **So sánh thêm Restormer**. Bộ đếm 3/3 dành cho ba mô hình chính. Phiên bản này dùng [kiến trúc của nhóm Restormer](https://github.com/swz30/Restormer/blob/main/basicsr/models/archs/restormer_arch.py), có giấy phép MIT kèm trong `studio/restormer_arch.py`. Phép đổi chiều tensor dùng trực tiếp PyTorch.

**Giảm lóa (tùy chọn)** dùng [Uformer và trọng số Flare7K++](https://github.com/ykdai/Flare7K) dành cho nghiên cứu phi thương mại theo [giấy phép S-Lab 1.0](https://github.com/ykdai/Flare7K/blob/main/LICENSE). Giấy phép đi kèm trong `studio/flare_arch.py`. Lệnh sau tải từ liên kết của tác giả, kiểm tra SHA-256, nạp thử trọng số và lưu `models_cache/flare7kpp.pth`. Có thể chạy lại để kiểm tra ngoại tuyến. Không cần cài Restormer để giảm lóa.

```powershell
.\.venv\Scripts\python.exe -m scripts.download_models --flare
```

**Tách chủ thể tự động & chấm điểm (tùy chọn — IS-Net & MobileSAM ONNX)** chạy offline trên CPU qua `onnxruntime` (nạp lười khi chọn chế độ tương ứng ở Bước 3). Trọng số được xác minh SHA-256 trước khi lưu vào `models_cache/isnet_general_use.onnx`, `models_cache/mobile_sam_encoder.onnx` và `models_cache/mobile_sam_decoder.onnx` (~220 MB tổng cộng).

```powershell
.\.venv\Scripts\python.exe -m scripts.download_models --subject
```

Hoặc trên Windows có thể dùng script nhanh `.\setup.cmd` (tạo `.venv`, cài thư viện, tải 3 model chính) và thêm cờ `--restormer`, `--flare` hoặc `--subject` khi cần.

Git repository và ZIP nộp bài không kèm model hay môi trường Python. Khi chuyển máy, có thể sao chép **toàn bộ** thư mục `models_cache` đã tải đủ sang cùng vị trí trong dự án mới. Vẫn cần cài thư viện ở Bước 2 trên máy mới.

### Bước 4 — Khởi động web

```powershell
$env:PYTHONUTF8="1"
$env:HF_HOME="$PWD\models_cache\huggingface"
$env:HF_HUB_OFFLINE="1"
$env:STUDIO_RUNTIME_DIR="$PWD\.demo_runtime\manual"
.\.venv\Scripts\python.exe -m uvicorn studio.app:app --host 127.0.0.1 --port 8000
```

Khi thấy `Uvicorn running on http://127.0.0.1:8000`, mở **http://127.0.0.1:8000** trong trình duyệt. Giữ cửa sổ PowerShell mở trong lúc sử dụng. Bấm **Ctrl+C** để dừng server.

Kho ảnh được lưu trong `.demo_runtime/manual/archive/` và dùng lại khi khởi động với cùng `STUDIO_RUNTIME_DIR`. Các phiên xử lý đang mở chỉ nằm trong RAM, cần xuất ZIP phiên nếu muốn lưu kết quả trước khi dừng server. Chọn đường dẫn runtime khác nếu muốn thử với một kho trống.

## 3. Chạy lại khi đã cài xong

Mở PowerShell tại thư mục dự án và chạy lệnh nhanh `.\start.cmd` (mặc định cổng `8000`, đổi cổng bằng `.\start.cmd 8001`), hoặc chạy trực tiếp khối lệnh sau (không cần cài lại thư viện hay tải lại model):

```powershell
$env:PYTHONUTF8="1"
$env:HF_HOME="$PWD\models_cache\huggingface"
$env:HF_HUB_OFFLINE="1"
$env:STUDIO_RUNTIME_DIR="$PWD\.demo_runtime\manual"
.\.venv\Scripts\python.exe -m uvicorn studio.app:app --host 127.0.0.1 --port 8000
```

Riêng máy làm đồ án đã có môi trường `.venv-clean` từ `requirements.txt`, có thể thay `.venv` trong lệnh cuối bằng `.venv-clean`.

### Chạy nhanh trên macOS / Linux

```bash
# Lần đầu: tạo .venv, cài thư viện và tải 3 model chính
bash setup.sh

# Tùy chọn: tải thêm mô hình mở rộng khi cần
bash setup.sh --restormer --flare --subject

# Khởi động web (mặc định cổng 8000; đổi cổng: bash start.sh 8001)
bash start.sh
```

*(Script `.sh` chưa được chạy nghiệm thu trên máy macOS/Linux thật; trên máy Apple Silicon macOS script tự bỏ `--index-url` CPU của Linux để cài bản PyTorch chuẩn.)*

## 4. Thử toàn bộ quy trình trên trình duyệt

### Cách nhanh — Demo một lần bấm

1. Mở web và chọn **Chạy demo 4 bước và lưu cảnh phi hành gia** ở Bước 1.
2. Chờ ứng dụng ghép ba ảnh, khử nhiễu DnCNN, tạo độ sâu, lưu kho và tìm kiếm cảnh vừa lưu. Lần đầu nạp model sẽ lâu hơn các lượt sau.
3. Chọn lại các tab để xem cặp điểm khớp, ảnh phục hồi và mặt nạ độ sâu. Nút demo đặt cấu hình Bước 1–3 về mặc định trước mỗi lượt chạy.

### Tự chạy bốn bước với ảnh của bạn

1. **Căn chỉnh và ghép.** Tải 1–3 ảnh PNG/JPG/WEBP (hỗ trợ cả PNG grayscale 16-bit), mỗi ảnh tối đa 20 MB. Với 2–3 ảnh, chọn cùng cảnh và có vùng chồng lấp. Bấm **Chạy Bước 1**. Xem trạng thái `accepted` hoặc `rejected`, lý do và các tab cặp điểm trước/sau lọc, inlier, warp và pixel hợp lệ. Nếu bị từ chối, bấm **Tiếp tục Bước 2 chỉ với ảnh tham chiếu**. Ảnh đơn có trạng thái `single_passthrough`.
2. **Phục hồi.** Sang Bước 2 để xem ảnh đầu vào, NLM hoặc Bilateral, DnCNN và kết quả **Ảnh thực tế**. Bấm lên ảnh đầu vào để dời vùng chi tiết ROI chung. Nếu có ảnh sạch cùng cảnh, tải ở Bước 1 để tính PSNR/SSIM và bản đồ sai khác. Khi không có ảnh đối chiếu hợp lệ, ứng dụng chỉ so trực quan.
3. **Hiệu ứng chiều sâu.** Chọn **Ảnh thực tế**, DnCNN hoặc baseline rồi sang Bước 3. Ảnh tự tải lên không có bản sạch mặc định dùng **Ảnh thực tế**. Demo mẫu vẫn dùng DnCNN. Độ sâu được chuẩn hóa theo phân vị `[2%, 98%]` kèm nút **Gợi ý Otsu** cạnh thanh ngưỡng và bokeh nền chuẩn hóa chống lem màu quanh biên chủ thể. Ngoài chế độ **Theo bản đồ độ sâu (mặc định)**, khi đã tải `--subject` có thể chuyển sang **Tự động tách chủ thể (IS-Net)** (tự fallback về độ sâu nếu không tách rõ) hoặc **Chấm điểm chọn vật thể (MobileSAM)** (bấm chuột trái giữ chủ thể, chuột phải hoặc nút **− Loại nền** để loại vùng dính nền, tối đa 16 điểm). Xem depth map, mặt nạ mềm, ảnh minh họa vùng lấy nét (vùng giữ nét giữ sáng kèm viền xanh lam khử răng cưa, hậu cảnh làm mờ phủ tối kèm chú thích màu) và ảnh hiệu ứng. Điều chỉnh cường độ mờ, ngưỡng giữ nét, độ rộng chuyển tiếp, giảm bão hòa nền hoặc đảo vùng nét. Chạy lại Bước 2 sẽ yêu cầu tạo lại Bước 3.
4. **Lưu và tìm kiếm.** Sang Bước 4, đặt tên và lưu cảnh (mặc định lập chỉ mục từ `restored.png`). Trên máy mới có kho trống, có thể bấm **Nạp kho ảnh thực tế (18 cảnh)** để thử tìm kiếm ngay trên 18 cảnh đời thực (offline, không cần chạy lại model), hoặc bấm **Nạp sẵn 4 cảnh mẫu vào kho**. Nhập câu tiếng Việt hoặc tiếng Anh, ví dụ `con tàu nhà hàng sáng đèn có cánh buồm trên sông ban đêm`, `nữ phi hành gia mặc đồ bảo hộ màu cam` hoặc `portrait of an astronaut in an orange suit`. Danh sách xếp theo cosine. Điểm quy đổi 0–100 trên giao diện chỉ dùng để trình bày.

### Cách chỉnh Bước 2 cho ảnh chụp

Để **Thêm nhiễu giả lập** ở 0. Chọn chế độ trong **Ảnh thực tế** rồi nhấn **Chạy Phục hồi ảnh** mỗi khi thay đổi thông số.

| Chế độ | Khi nào dùng | Thao tác |
|---|---|---|
| Tự động theo độ sáng | Ảnh điện thoại, chưa rõ cần nâng sáng bao nhiêu | Bắt đầu với khử nhiễu 55, nâng sáng 65. Ứng dụng giảm dần mức nâng theo trung vị độ sáng Y và tắt nâng khi Y ≥ 92/255. |
| Chỉ khử nhiễu | Cảnh đủ sáng, cần giữ ánh sáng ban đầu hoặc so sánh với DnCNN | Tăng cường độ nếu vùng phẳng còn hạt. Giảm nếu chữ nhỏ hay vân bề mặt bị mịn. |
| Ban đêm | Chủ thể tối nhưng nền có nhiều đèn, chế độ tự động nâng quá ít | Chủ động chỉnh mức nâng. Thử 40–65 trước, giảm nếu ảnh bị bạc màu. Đặt khử nhiễu 0 để chỉ nâng sáng. |

Nhánh ảnh thực tế ước lượng nhiễu luma ở hai tỉ lệ (1× và 1/2× để bắt nhiễu trải rộng sau warp bilinear Bước 1), dùng bộ lọc Wiener cục bộ ở hai tỉ lệ trên kênh sáng và hai kênh màu, sau đó nâng vùng tối theo ánh sáng lân cận và giới hạn theo kênh màu sáng nhất. Chạy offline, không cần tải thêm trọng số. Ánh đèn đã bão hòa, lóa ống kính hoặc nhòe chuyển động có thể vẫn còn. Thanh **Cường độ Baseline** chỉ tác động lên NLM hoặc Bilateral.

Nhấn vào vùng tối trên ảnh đầu vào, mở **So sánh trước và sau bằng thanh trượt** rồi chọn **Vùng ROI ×2** hoặc **×4**. Đổi ảnh bên phải để đối chiếu DnCNN với cách xử lý mới ở cùng vị trí. **Tải ảnh thực tế (PNG)** lưu kết quả ở kích thước xử lý. Nguồn chọn cho Bước 3 quyết định ảnh phục hồi lưu vào kho. Với ảnh đối chiếu cùng độ sáng, dùng **Chỉ khử nhiễu** khi so PSNR/SSIM để tránh tính thay đổi phơi sáng vào sai số.

### Giảm quầng và vệt sáng ở Bước 2

1. Tải ảnh ở Bước 1, để trống ảnh sạch nếu không có, rồi sang Bước 2. Với ảnh thật, giữ nhiễu giả lập bằng 0. Khi đã cài Flare7K++, web chọn **Tự động theo vùng lóa** với ảnh tải lên không kèm bản sạch. Chế độ này xét vùng lóa ngay cả khi trung vị độ sáng toàn ảnh cao. Cảnh có tín hiệu yếu được bỏ qua. Chế độ **Chỉ khử nhiễu** luôn tắt cả giảm lóa và nâng sáng.
2. Với quầng đèn lớn, chỉnh **Giảm quầng sáng**. Với tia kéo dài, chỉnh **Giảm vệt sáng**. Mặc định là 80 và 95 trên thang 100. Chọn **Thủ công** nếu muốn ép xử lý. Đặt một thanh về 0 để xem riêng hiệu quả của thanh kia. Nếu đèn hoặc chữ bị tối, hạ cường độ. Đặt nâng sáng và khử nhiễu về 0 nếu chỉ muốn thử giảm lóa.
3. Nhấn **Chạy Phục hồi ảnh**. Khi xử lý có hiệu lực, mở thanh trượt, chọn **Trước giảm lóa** bên trái và **Ảnh thực tế** bên phải để so cùng mức khử nhiễu và nâng sáng. Có thể phóng to ROI và tải PNG. Bước 3, kho và ZIP dùng nguồn được chọn. Bản trước giảm lóa của nhánh ảnh thực tế nằm trong ZIP phiên dưới tên `step2_before_glare.png`.
4. Chọn **Tắt** để quay về kết quả cũ. Khi gọi API trực tiếp, đặt `glare_mode` là `auto`, `manual` hoặc `off` (mặc định API), `halo_strength` và `streak_strength` từ 0 đến 100.

Flare7K++ nhận ảnh giữ nguyên tỉ lệ với cạnh dài 512 pixel. Chương trình đệm mỗi chiều đến bội số 128, bỏ phần đệm sau suy luận, rồi đối chiếu ảnh sạch dự đoán và lớp lóa dự đoán. Chênh lệch từng kênh RGB được áp dụng cục bộ. Bộ lọc hình thái xét 36 hướng ở hai độ rộng để tách vệt dài khỏi quầng lan tỏa. Hai thanh chỉnh điều khiển hai thành phần riêng. Với ảnh có tín hiệu yếu, chế độ thủ công có thể tác động cả lên đường thẳng sáng trong cảnh.

Ứng dụng giảm lóa trên ảnh ở mức sáng ban đầu trước khi khử nhiễu thích nghi và nâng sáng. Restormer nhận hiệu chỉnh trên ảnh đã khử nhiễu trước khi nâng sáng. Hai nhánh dùng chung bản đồ khi đầu vào không đổi. Baseline và DnCNN vẫn độc lập. Các số trên giao diện biểu thị cường độ lọc. Khi ứng dụng bỏ qua giảm lóa, nhánh ảnh thực tế vẫn có thể thay đổi vì khử nhiễu và nâng sáng.

Nên so sánh cả vùng nền, biên chữ và nguồn đèn. Mô hình có thể bỏ sót bóng phản xạ màu tách xa nguồn, tia nắng và vệt mờ. Vùng cháy sáng có thể đã mất chi tiết. Nếu trời hoặc đèn thật bị đổi màu, hạ cường độ hoặc chọn Tắt, rồi chạy lại Bước 2.

### Dùng Restormer và so sánh công bằng

1. Tải ảnh bất kỳ ở Bước 1. Ứng dụng xử lý theo nội dung ảnh. Tệp gốc không bị ghi đè. Với ảnh chụp, để nhiễu giả lập bằng 0.
2. Chọn **Chỉ khử nhiễu** và bật **So sánh thêm Restormer** rồi nhấn **Chạy Phục hồi ảnh**. Ba nhánh DnCNN, lọc thích nghi (Ảnh thực tế) và Restormer nhận chính xác cùng một đầu vào. Thanh khử nhiễu ảnh thực tế chỉ chỉnh bộ lọc thích nghi. Restormer chạy theo ô tối đa 160 × 160 px có chồng lấp và hòa trộn, không thu nhỏ thêm ở Bước 2. Kết quả có thể hơi khác suy luận toàn khung. Trên CPU có thể mất vài phút cho ảnh 1280 px.
3. Soi cùng vùng ROI trên cả ba bản. Đối chiếu cả vùng phẳng và chi tiết nhỏ. Chọn **Restormer** làm nguồn Bước 3 nếu kết quả phù hợp. Lựa chọn này cũng quyết định ảnh được lưu vào kho sau Bước 3.
4. Với ảnh tối, thử **Tự động** hoặc **Ban đêm** rồi chạy lại. Ứng dụng dùng lại kết quả Restormer nếu đầu vào không đổi và áp cùng mức nâng sáng với nhánh thích nghi. DnCNN giữ nguyên để đối chiếu. Có thể tải riêng bản Restormer gốc và bản đã chỉnh sáng hoặc giảm lóa. Không dùng bản nâng sáng để kết luận chất lượng khử nhiễu.

Để chạy thử trên cả bộ ảnh từ manifest, dùng một thư mục kết quả mới.

```powershell
$env:STUDIO_RUNTIME_DIR="$PWD\.demo_runtime\compare"
.\.venv\Scripts\python.exe -m scripts.compare_restormer --manifest data/real_photos/manifest.json --out dist/compare_run_01
```

Mỗi cảnh tạo sáu PNG gồm đầu vào, DnCNN, lọc thích nghi, Restormer, lọc thích nghi tự nâng sáng và Restormer ở cùng mức nâng sáng. `results.json` ghi thời gian từng phương pháp, độ sáng và mức thay đổi pixel. Mức thay đổi lớn hơn không đảm bảo chất lượng tốt hơn. Nếu tệp đã di chuyển vào thư mục con, lệnh chỉ dùng tệp cùng tên khi có đúng một kết quả trong thư mục của cảnh.

### Khi ghép 2–3 ảnh

- Chụp cùng cảnh, giữ mức zoom và xoay máy tại chỗ. Chừa khoảng nửa khung chung giữa hai ảnh liền nhau nếu có thể. Với 3 ảnh, kiểm tra dòng tên tệp trước khi chạy, ảnh giữa phải được đánh dấu **(mốc)**.
- Web dùng SIFT hoặc ORB rồi kiểm tra Homography bằng RANSAC. Với cảnh phẳng, web bù sáng và trộn theo khoảng cách. Nếu các góc ngang cùng kích thước có nhiều lớp dịch chuyển hoặc biến dạng lớn và đủ điểm ủng hộ, web tự chọn **Ghép ngang**. Thuật toán giữ tỉ lệ gốc, tìm đường nối chi phí thấp, hòa trộn hai dải tần và cắt về các hàng có dữ liệu ở mọi ảnh. Nhánh này không dùng điểm chọn tay.
- Bấm **Tải ảnh ghép** để lấy PNG ngay ở Bước 1. Tỷ lệ inlier và phần chồng lấp đo ở bước kiểm tra hình học. Luôn xem ảnh cuối ở kích thước thật, nhất là vùng có vật chuyển động hoặc vật rất gần máy.
- Ở Bước 2, mỗi cảnh mới có σ = 0. Để trống ô ảnh sạch với ảnh chụp thông thường. Với một ảnh sạch, có thể thử σ = 20 để đánh giá khử nhiễu giả lập. Nếu dùng tệp đối chiếu, chọn các ảnh chính trước rồi chọn bản sạch tương ứng. Web kiểm tra nội dung và thử căn chỉnh trước khi tính điểm. Mở mục **So sánh trước và sau bằng thanh trượt** để xem cùng vị trí.
- Máy chủ giữ tối đa 8 phiên xử lý trong một tiến trình. Khi có phiên mới, các phiên không dùng trong 60 phút và phiên ít dùng gần đây nhất vượt giới hạn sẽ được dọn. Xuất ZIP phiên hoặc lưu vào bộ sưu tập trước khi chuyển qua nhiều cảnh.

### Thử bảy ảnh thật của nhóm

![Kết quả ghép ngang tự động từ ba ảnh bàn học](examples_output/real_photos/desk_3view/step1_merged.png)

- Ở Bước 1, chọn ba PNG trong [desk_3view](data/real_photos/desk_3view/) để thử ghép bàn học. Bốn cảnh còn lại trong [manifest](data/real_photos/manifest.json) là ảnh đơn độc lập.
- Ba bộ ảnh kiểm thử ghép ngang/phối cảnh bổ sung đã được tách riêng trong [data/real_photos/multiview_tests/](data/real_photos/multiview_tests/): `study_desk_laptop_3view` (`accepted · homography`), `hallway_bench_3view` (`accepted · translation_seam`) và `lab_grid_door_3view` (ca lỗi `rejected` thực tế do ít vùng chồng lấp và họa tiết lưới lặp lại).
- Để thử tìm kiếm đa cảnh phong phú ngay ở Bước 4, bấm nút **Nạp kho ảnh thực tế (18 cảnh)** (nạp ngoại tuyến từ [showcase_collection.zip](examples_output/real_photos/showcase_collection.zip), gồm 5 cảnh ảnh thật báo cáo, 2 cảnh ghép mới và 11 cảnh đời thực đa dạng).
- Để đối chiếu đúng bảng số liệu năm cảnh của báo cáo, vào **Bước 4 → Nhập bộ sưu tập**, chọn [collection.zip của năm cảnh thật](examples_output/real_photos/collection.zip) vào một kho trống.
- Thử câu `máy tính xách tay và các chai nước trên bàn gỗ`, `con tàu nhà hàng sáng đèn có cánh buồm trên sông ban đêm` hoặc `a brightly lit bridge reflected in the river at night`.
- Có thể nhập [kho bốn cảnh mẫu](examples_output/verified/collection.zip), hoặc bấm **Nạp sẵn 4 cảnh mẫu vào kho** để chạy model và tạo lại các cảnh mẫu trên máy.

## 5. Lưu kết quả và chuyển bộ sưu tập sang máy khác

| Thao tác | Cách dùng |
|---|---|
| Xuất phiên xử lý | Nút xuất ZIP tại Bước 3 lưu các bước còn hiệu lực, tham số và `report.json`. |
| Xuất bộ sưu tập | **Xuất bộ sưu tập (.zip)** tại Bước 4 lưu `manifest.json` và ảnh từng cảnh. |
| Nhập bộ sưu tập | Cài thư viện, tải model, mở Bước 4 và chọn **Nhập bộ sưu tập**. Ứng dụng dựng chỉ mục trên máy nhận. |
| Dựng lại chỉ mục | Bấm **Dựng lại chỉ mục (Rebuild)** nếu cần tái tạo vector từ ảnh đã lưu. |

Hai tệp `restored.png` và `depth_effect.png` được lưu riêng. Kho dùng Write-Ahead Journal để phục hồi giao dịch dở dang sau khi tiến trình bị gián đoạn. Bộ test mô phỏng các điểm gián đoạn, chưa thử cắt điện trên thiết bị thật. Các lệnh trong README dùng runtime riêng, không sửa kho gốc tại `data/archive/` trên máy làm đồ án.

## 6. Khi gặp lỗi

| Hiện tượng | Cách xử lý |
|---|---|
| `python` không được nhận diện | Cài Python 3.12, thêm vào PATH và mở lại PowerShell. |
| `No module named uvicorn` hoặc thiếu thư viện | Chạy lại Bước 2, dùng đúng `.venv\Scripts\python.exe`. |
| Không mở được web | Chờ dòng `Uvicorn running`, kiểm tra server còn chạy, mở đúng địa chỉ và cổng. |
| Cổng 8000 đang dùng, lỗi 10048 | Đổi `--port 8000` thành `--port 8001` và mở `http://127.0.0.1:8001`. |
| HTTP 503, thiếu model hoặc trọng số hỏng | Dừng server, bật Internet, chạy lại Bước 3 để kiểm tra/tải trọng số, rồi khởi động lại. |
| Mất mạng khi tải model | Giữ cache hiện có và chạy lại Bước 3 sau khi kết nối ổn định. |
| Ghép ảnh bị `rejected` | Đọc lý do, chọn ảnh cùng cảnh và có họa tiết chồng lấp, hoặc tiếp tục bằng ảnh tham chiếu. |
| Không có PSNR/SSIM | Tải ảnh sạch cùng cảnh, đúng hệ tọa độ. Ảnh thực không có GT chỉ đánh giá trực quan. |
| Tìm kiếm không có kết quả | Lưu ít nhất một cảnh hoặc nhập `collection.zip` tại Bước 4. |
| Truy vấn trống, HTTP 422 | Nhập câu mô tả có nội dung. |
| Xử lý CPU lâu hoặc thiếu RAM | Chờ model chạy xong, đóng ứng dụng nặng, thử ảnh đơn hoặc ảnh nhỏ hơn. |

## 7. Cấu trúc dự án và phương pháp

```text
setup.cmd / start.cmd         Script cài đặt và khởi chạy nhanh trên Windows
setup.sh / start.sh           Script cài đặt và khởi chạy nhanh trên macOS / Linux
studio/                       FastAPI và các module xử lý bốn bước
static/                       Giao diện HTML, CSS, JavaScript
scripts/                      Tải model, đánh giá, tạo kho 18 cảnh, tài liệu và đóng gói
tests/                        Kiểm thử core, API, kho và trình duyệt
data/samples/                 Bốn cảnh mẫu và một trường hợp lỗi
data/real_photos/             Bảy ảnh thật báo cáo, manifest Việt–Anh và multiview_tests/ (3 bộ ảnh test Bước 1)
examples_output/verified/     Kết quả mẫu và đánh giá định lượng
examples_output/real_photos/  Kết quả ảnh thật, kho 5 cảnh báo cáo (collection.zip) và kho 18 cảnh thực tế (showcase_collection.zip)
docs/                         SPEC, thông tin nhóm, report, slides, video
models_cache/                 Tạo khi tải model, không đưa vào Git
.demo_runtime/                Tạo khi chạy local, không đưa vào Git
```

| Bước | Phương pháp | Đầu ra |
|---|---|---|
| 1 | SIFT/ORB, Lowe, RANSAC, kiểm tra homography, ghép phối cảnh hoặc ghép ngang tự chọn đường nối | Ảnh ghép, trạng thái, cặp điểm và mặt nạ hợp lệ |
| 2 | Bilateral/NLM, Color Blind DnCNN, lọc thích nghi, Restormer tùy chọn và nâng sáng ảnh thực tế | Ảnh đối chiếu, ROI, PSNR/SSIM khi có GT |
| 3 | Depth Anything V2 Small (chuẩn hóa phân vị [2%, 98%], gợi ý Otsu), mặt nạ mềm, bokeh chống lem màu; tùy chọn tách chủ thể IS-Net & MobileSAM (ONNX) | Độ sâu tương đối, vùng lấy nét sáng/tối + viền xanh lam và ảnh bokeh |
| 4 | Multilingual SigLIP thống nhất cho ảnh/văn bản | Vector 768 chiều, tìm kiếm cosine Việt–Anh, kho mẫu/18 cảnh thực tế, export/import |

Bộ mẫu dẫn xuất từ ảnh của `scikit-image`. Nguồn và thông tin sử dụng từng ảnh được ghi trong [manifest mẫu](data/samples/manifest.json), gồm ảnh phi hành gia NASA, cà phê, tên lửa và mèo. Bảy ảnh thật do nhóm cung cấp đã được xoay theo EXIF và thu nhỏ để chạy thử. Repository chỉ chứa bộ ảnh đã chọn và minh chứng liên quan.

## 8. Kết quả và giới hạn

Kết quả ghi nhận trên **CPU, PyTorch 2.7.1+cpu**. Xem [verification.json](docs/verification.json), [thí nghiệm phục hồi](examples_output/verified/experiments_summary.json) và [đánh giá ngữ nghĩa](examples_output/verified/semantic_eval.json).

| Phạm vi | Kết quả ghi nhận |
|---|---|
| Phục hồi bốn cảnh mẫu | DnCNN trung bình PSNR 32,16 dB, SSIM 0,8696. |
| Tìm kiếm bộ tám cảnh | Top-1 và Top-3 đúng 12/12 câu trong miền, kiểm tra thêm bốn câu ngoài miền. |
| Tái lập chỉ mục | Thứ hạng giữ nguyên sau cold rebuild, chênh lệch cosine tối đa 0,0. |
| Bảy ảnh thật, năm cảnh | Ba ảnh bàn học ghép `accepted`, 140/291 inlier, overlap tối thiểu 50,26%. |
| Tìm kiếm ảnh thật | Đúng hạng 1 ở 5/5 câu tiếng Việt và 5/5 câu tiếng Anh trong kho riêng. |
| Kiểm thử sau khi cập nhật ghép ảnh | Môi trường đầy đủ đạt 57 passed. Môi trường tối giản đạt 53 passed, 1 skipped vì thiếu Playwright. |
| Kiểm thử tự động hiện tại | 109 passed (gồm căn chỉnh/đường nối panorama, khử nhiễu 2 tỉ lệ, Flare7K++, Restormer, Otsu/anti-halo bokeh, IS-Net/MobileSAM, lớp biên Bước 3, nạp kho 18 cảnh thực tế 6/6 Top-1 Việt–Anh, khôi phục kho sau sự cố và kiểm thử trình duyệt Playwright). |

Ảnh bàn học dùng cạnh dài 720 px mỗi góc, bốn ảnh đơn dùng 1280 px. Bộ ảnh thật không có ảnh sạch nên PSNR/SSIM bằng `null`, dùng so sánh ROI để đánh giá. Trong bộ kết quả benchmark đã lưu, ảnh đưa vào Bước 3–4 là đầu ra DnCNN.

[Ảnh ghép tự động](examples_output/real_photos/desk_3view/step1_merged.png) rộng 1479 × 510 px với SIFT mặc định. Phần chữ và bàn phím giữ nguyên tỉ lệ, còn vệt nối nhẹ ở nền sau máy. [Ảnh đối chiếu thủ công](examples_output/real_photos/desk_manual.png), tạo bằng `scripts.desk_panorama`, dùng các điểm chọn riêng cho bộ ba này và chỉ để minh họa. Kết quả đo, kho và demo tự động sử dụng ảnh ghép tự động.

Các hạn chế quan sát được gồm mặt nạ độ sâu bỏ sót dãy ghế trong phòng họp, làm mờ dây cầu ở xa, và DnCNN có thể làm mịn chi tiết khi nhiễu thực khác với nhiễu Gaussian. Độ sâu chưa hiệu chuẩn theo mét. Bộ truy vấn nhỏ, các cảnh khác biệt, nên kết quả tìm kiếm chưa đại diện cho kho lớn. Cosine chưa có ngưỡng từ chối câu ngoài miền.

Code có đường chạy CUDA FP16 và thử lại CPU khi CUDA hết bộ nhớ, đã kiểm thử bằng mô phỏng. Nhóm chưa đo tốc độ hoặc VRAM trên GPU thật. Các hướng dẫn chạy đã được kiểm chứng trên Windows. Docker và Linux chưa được chạy nghiệm thu.

## 9. Chạy thí nghiệm bằng dòng lệnh

Dùng môi trường đã cài ở phần 2, chuẩn bị model rồi đặt các biến môi trường trước khi chạy.

```powershell
$env:PYTHONUTF8="1"
$env:HF_HOME="$PWD\models_cache\huggingface"
$env:HF_HUB_OFFLINE="1"
$env:STUDIO_RUNTIME_DIR="$PWD\.demo_runtime\experiments"

# Kiểm tra manifest và chạy bốn bước trên ảnh thật
.\.venv\Scripts\python.exe -m scripts.evaluate_real_photos --check-empty
.\.venv\Scripts\python.exe -m scripts.evaluate_real_photos

# Tạo bản ghép thủ công để đối chiếu
.\.venv\Scripts\python.exe -m scripts.desk_panorama

# Chạy lại benchmark vào thư mục mới
.\.venv\Scripts\python.exe -m scripts.evaluate_experiments --output-dir .demo_runtime/experiments_run
```

Đánh giá ảnh thật mặc định ghi vào `examples_output/real_photos/` và dựng lại kho riêng ở đó. Dùng `--output .demo_runtime/real_run` nếu muốn giữ nguyên kết quả đã cung cấp. Có thể thêm `--allow-reference-fallback` để tiếp tục bằng ảnh tham chiếu khi bị từ chối. Xem [hướng dẫn dữ liệu thật](data/real_photos/README.md) và [bảng kết quả](examples_output/real_photos/summary.md).

## 10. Kiểm thử, tạo tài liệu và ZIP nộp bài

Phần này dành cho người phát triển. Máy chỉ dùng web cần thực hiện phần 2–4.

Cài các thư viện bổ sung và Chromium trong môi trường hiện tại. `build_documents` sử dụng font Arial trong `C:/Windows/Fonts`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:PLAYWRIGHT_BROWSERS_PATH="$PWD\models_cache\playwright"
.\.venv\Scripts\python.exe -m playwright install chromium
```

Để lập báo cáo, tạo thêm môi trường `.venv-clean` riêng theo mục 2 với CPU PyTorch và `requirements.txt`, bỏ qua các gói phát triển. Kết quả của cả hai môi trường được ghi vào hai tệp JUnit để tạo báo cáo.

Sau đó chạy kiểm thử, tạo lại tài liệu và đóng gói theo thứ tự. Kiểm tra mỗi lệnh trả thành công trước khi sang lệnh tiếp theo. Dự án đã có sẵn bộ minh chứng trong repository.

```powershell
$env:PYTHONUTF8="1"
$env:HF_HOME="$PWD\models_cache\huggingface"
$env:HF_HUB_OFFLINE="1"
$env:STUDIO_RUNTIME_DIR="$PWD\.demo_runtime\verification"
$env:PLAYWRIGHT_BROWSERS_PATH="$PWD\models_cache\playwright"

.\.venv\Scripts\python.exe -m pytest -q --junitxml=docs/test-results.xml
.\.venv-clean\Scripts\python.exe -m pytest -q --junitxml=docs/test-results-clean.xml
.\.venv\Scripts\python.exe -m scripts.capture_examples --verify
.\.venv\Scripts\python.exe -m scripts.build_documents
.\.venv\Scripts\python.exe -m scripts.package_submission --group-id 204
.\.venv\Scripts\python.exe -m scripts.verify_submission dist/final_group_204.zip
```

`build_documents` đọc kết quả JUnit và các JSON minh chứng, xuất [report.pdf](docs/report.pdf), [slides.pdf](docs/slides.pdf) và `docs/verification.json`.

ZIP xuất tại `dist/final_group_204.zip`. Script kiểm định giải nén vào thư mục sạch, dùng model đã tải trên máy để chạy đủ bốn bước, kiểm tra import, rebuild và các thứ hạng ảnh thật. ZIP không kèm model/cache, môi trường Python, kho làm việc, ảnh dự phòng và XML kiểm thử.

## 11. Demo và Docker tùy chọn

Nhóm chọn **web local kèm [video 44,64 giây](docs/demo.mp4)**. Video trình diễn bộ mẫu, ghép ba ảnh thật và các tình huống lỗi, riêng phản hồi HTTP 503 thiếu model được mô phỏng có ghi nhãn. Ảnh thật nằm ở trang 9–10 báo cáo và slide 10–12. Chưa có dịch vụ web công khai. Mục 5.4 của đề cho phép local kèm video khi hosting hoặc quota cản trở truy cập.

Có thể build Docker bằng [Dockerfile](Dockerfile). Lần build cần Internet. Tham số `PRELOAD_MODELS=1` tải trọng số vào image, để container có model ngay khi chạy.

```powershell
docker build --build-arg PRELOAD_MODELS=1 -t studio-group-204 .
docker run --rm -p 7860:7860 -v studio204-runtime:/tmp/studio_runtime studio-group-204
```

Mở `http://127.0.0.1:7860`. Named volume `studio204-runtime` lưu kho giữa các lần chạy. Docker dùng Python 3.12, tài khoản không phải root và cổng 7860. Nhóm chưa chạy nghiệm thu container hay triển khai Hugging Face Spaces.

## 12. Thành viên và đóng góp

Phân công và tỷ lệ **1/3 mỗi người** đã được nhóm xác nhận trong [group.json](docs/group.json).

| Họ và tên | MSSV | Phân công | Tỷ lệ |
|---|---|---|---|
| Nguyễn Vũ Tuấn Khoa | 23200096 | Căn chỉnh và ghép ảnh, dữ liệu mẫu, kiểm thử hình học | 1/3 |
| Lê Ngọc Long | 23200107 | DnCNN và baseline, chiều sâu, PSNR/SSIM | 1/3 |
| Nguyễn Thanh Tuấn | 23200162 | Kho ngữ nghĩa, giao diện web, export/import, tích hợp và tài liệu | 1/3 |
