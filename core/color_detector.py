import cv2
import numpy as np


def detect_plate_color(crop_bgr: np.ndarray) -> tuple[str, bool]:
    """Phân loại 5 màu nền biển số Việt Nam: Trắng, Vàng, Xanh dương, Đỏ, Xanh lá.
    Trả về (ten_mau, can_dao_mau_ocr).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return "Không rõ", False

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    total = float(crop_bgr.shape[0] * crop_bgr.shape[1])
    if total <= 0:
        return "Không rõ", False

    sat_mask = (s > 60) & (v > 45)

    yellow_ratio = np.count_nonzero((h >= 15) & (h <= 36) & sat_mask) / total
    blue_ratio = np.count_nonzero((h >= 92) & (h <= 135) & sat_mask) / total
    green_ratio = np.count_nonzero((h >= 37) & (h <= 88) & sat_mask) / total
    red_ratio = np.count_nonzero(((h <= 10) | (h >= 170)) & sat_mask) / total

    scores = {
        "Vàng": yellow_ratio,
        "Xanh dương": blue_ratio,
        "Xanh lá": green_ratio,
        "Đỏ": red_ratio,
    }
    best_color, best_ratio = max(scores.items(), key=lambda kv: kv[1])

    if best_ratio >= 0.16:
        # Biển nền màu thường có chữ sáng -> bật chế độ đảo màu hỗ trợ Tesseract
        return best_color, True

    # Kiểm tra biển nền đen/tối (nếu có)
    dark_ratio = np.count_nonzero(v < 65) / total
    if dark_ratio > 0.65:
        return "Đen", True

    return "Trắng", False
