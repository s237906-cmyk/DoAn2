from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
CROPS_DIR = DATA_DIR / "crops"
DB_PATH = DATA_DIR / "bien_so_vn.db"

# Model YOLO nhận diện biển số VN (nếu có đặt tại models/plate_best.pt)
PLATE_MODEL_PATH = MODELS_DIR / "plate_best.pt"
# Model YOLO tìm xe (fallback lọc biển nằm trên xe, giảm nhận nhầm quảng cáo)
VEHICLE_MODEL_NAME = "yolov8n.pt"
VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck

PLATE_CONF_THRESHOLD = 0.35
VEHICLE_CONF_THRESHOLD = 0.30

# Đường dẫn tesseract.exe: ưu tiên bản nhúng trong bien_so_ai, fallback C:\Program Files
_LOCAL_TESSERACT = BASE_DIR / "Tesseract-OCR" / "tesseract.exe"
_FALLBACK_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

if _LOCAL_TESSERACT.exists():
    TESSERACT_CMD = str(_LOCAL_TESSERACT)
elif _FALLBACK_TESSERACT.exists():
    TESSERACT_CMD = str(_FALLBACK_TESSERACT)
else:
    TESSERACT_CMD = None