# Hệ thống nhận diện và đọc biển số xe Việt Nam (`bien_so_ai`)

Ứng dụng nhận diện biển số xe Việt Nam phục vụ **Đồ án 2**, kết hợp phát hiện 2 tầng với YOLOv8, nhận diện ký tự kép (OCR), chuẩn hóa quy chuẩn biển số VN, biểu quyết theo khung hình video và lưu trữ lịch sử bằng SQLite/CSV.

## Kiến trúc tổng thể

- **Giao diện người dùng (`main_gui.py`):** Giao diện desktop (PyQt/Tkinter) hỗ trợ chọn ảnh/video/luồng xử lý, xem khung phát hiện, kết quả OCR và xuất dữ liệu.
- **Phát hiện 2 tầng (Dual-Stage Detection):**
  - Tầng chính: `models/plate_best.pt` (YOLOv8 fine-tune riêng cho biển số xe Việt Nam).
  - Tầng dự phòng: `yolov8n.pt` (fallback khi model chuyên biệt không khả dụng).
- **Nhận diện ký tự kép (Dual OCR):** RapidOCR làm luồng chính, Tesseract OCR làm fallback.
- **Hậu xử lý & lưu trữ:** Chuẩn hóa biển số VN, video voting, lưu lịch sử SQLite/CSV.

## Huấn luyện mô hình (`plate_best.pt`)

- **Nền tảng:** Kaggle Notebooks (GPU), do train cục bộ trên Windows (`.venv`, RTX 3050 4GB, `torch-2.6.0+cu124`) gặp lỗi `CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH`.
- **Dataset:** `vn-plate-yolov8` (~2,112 ảnh `train`, 200 ảnh `valid`, 101 ảnh `test`, class `plate`).
- **Cấu hình:** `model=yolov8n.pt`, `imgsz=640`, `batch=16`, `epochs=50`.
- **Tài liệu thực nghiệm:** `docs/train_results/`

| Mô hình | Split | Precision | Recall | mAP@50 | mAP@50-95 | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `plate_best.pt` | `valid` | N/A | N/A | N/A | N/A | Epoch cuối trong `results.csv` |
| `plate_best.pt` | `test` | <!-- điền --> | <!-- điền --> | <!-- điền --> | <!-- điền --> | Đánh giá độc lập (nếu có) |
