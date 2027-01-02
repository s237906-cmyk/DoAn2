from fastapi import FastAPI, File, UploadFile
import numpy as np
import cv2
import main_gui as core

app = FastAPI()

@app.get("/health")
def health():
    return {
        "ok": True,
        "has_analyze_frame": hasattr(core, "analyze_frame"),
        "plate_model": getattr(core, "plate_model", None) is not None,
        "veh_model": getattr(core, "veh_model", None) is not None,
        "rapid_ocr": getattr(core, "rapid_ocr", None) is not None,
    }

@app.post("/api/recognize")
async def recognize(file: UploadFile = File(...)):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"error": "Ảnh không hợp lệ"}
    # Đổi tên hàm/tham số cho khớp đúng chữ ký trong main_gui.py của bạn
    return core.analyze_frame(frame)
