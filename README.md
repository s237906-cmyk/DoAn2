# Hệ thống nhận diện và đọc biển số xe Việt Nam (`bien_so_ai`)

Ứng dụng nhận diện và đọc biển số xe Việt Nam phục vụ **Đồ án 2**, kết hợp phát hiện đối tượng 2 tầng với **YOLOv8**, nhận diện ký tự kép (**Dual OCR**), chuẩn hóa định dạng theo quy chuẩn biển số VN, biểu quyết theo khung hình video (**video voting**) và lưu trữ lịch sử bằng **SQLite / CSV**.

## Tính năng chính
- **Giao diện desktop (`main_gui.py`)**: Hỗ trợ nạp ảnh, video hoặc luồng xử lý, hiển thị khung phát hiện, kết quả OCR và quản lý/xuất dữ liệu.
- **Phát hiện 2 tầng (Dual-Stage Detection)**:
  - **Model chính**: `models/plate_best.pt` (YOLOv8 fine-tune cho biển số xe Việt Nam).
  - **Model dự phòng**: `yolov8n.pt` (fallback khi model chuyên biệt không khả dụng).
- **Nhận diện ký tự kép (Dual OCR)**: **RapidOCR** làm luồng chính, **Tesseract OCR** làm fallback khi cần dự phòng.
- **Hậu xử lý & lưu trữ**:
  - Chuẩn hóa biển số theo quy chuẩn Việt Nam (`core/plate_rules.py`) và hỗ trợ nhận diện màu sắc (`core/color_detector.py`).
  - **Video voting**: Tổng hợp kết quả qua nhiều khung hình để giảm nhiễu và hiện tượng nháy ký tự.
  - **Lưu trữ**: Ghi lịch sử nhận diện vào SQLite (`data/bien_so_vn.db`) và xuất CSV (`storage/database.py`).

## Cấu trúc thư mục
```text
bien_so_ai/
├── ai/
│   ├── __init__.py
│   ├── tesseract_ocr.py
│   └── yolo_detector.py
├── core/
│   ├── __init__.py
│   ├── color_detector.py
│   └── plate_rules.py
├── storage/
│   ├── __init__.py
│   └── database.py
├── data/
│   ├── .gitkeep
│   └── bien_so_vn.db
├── models/
│   ├── .gitkeep
│   └── plate_best.pt
├── docs/
│   └── train_results/
├── config.py
├── main_gui.py
├── requirements.txt
└── README.md
```

## Huấn luyện mô hình (`models/plate_best.pt`)
- **Nền tảng**: Kaggle Notebooks (GPU), do huấn luyện cục bộ trên Windows gặp lỗi stream CUDA/cuDNN.
- **Dataset**: `vn-plate-yolov8` (~2,112 ảnh train, 200 ảnh valid, 101 ảnh test, định dạng YOLOv8, nhãn `plate`).
- **Cấu hình huấn luyện**: `yolov8n.pt`, `imgsz=640`, `batch=16`, `epochs=50` (Ultralytics `8.4.26`, optimizer `AdamW`, bản quyền AGPL-3.0).
- **Kết quả & biểu đồ**: Lưu tại `docs/train_results/` (`results.csv`, `results.svg`, `confusion_matrix.svg`, `BoxPR_curve.svg`, `val_batch0_pred.jpg`; cùng các tệp đối chiếu như `BoxR_curve.svg`, `confusion_matrix_normalized.svg`, `labels.jpg` nếu có).

## Cài đặt và chạy
```bash
git clone https://github.com/s237906-cmyk/DoAn2.git
cd DoAn2

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python main_gui.py
```

## Ghi chú vận hành & khắc phục sự cố
- **Tesseract OCR**: Đảm bảo đã cài đặt Tesseract trên hệ thống (và cấu hình đường dẫn nếu cần) để luồng fallback hoạt động ổn định.
- **Checkpoint & đánh giá**: Nên đối chiếu `plate_best.pt` với `last.pt` (nếu có) và chạy `val` trên tập test sạch trước khi báo cáo hoặc triển khai thực tế.
- **Dữ liệu & bản quyền**: Kiểm tra điều khoản **AGPL-3.0** của Ultralytics khi phân phối mã nguồn/trọng số; tránh commit nhầm file tạm lớn ngoài `models/plate_best.pt` nếu repo có giới hạn dung lượng.