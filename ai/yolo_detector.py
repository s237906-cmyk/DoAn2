from pathlib import Path
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


class YoloPlateDetector:
    def __init__(
        self,
        plate_model_path: Path,
        vehicle_model_name: str = "yolov8n.pt",
        vehicle_class_ids: set[int] | None = None,
        plate_conf: float = 0.35,
        vehicle_conf: float = 0.30,
    ):
        self.plate_model = None
        self.vehicle_model = None
        self.vehicle_class_ids = vehicle_class_ids or {2, 3, 5, 7}
        self.plate_conf = plate_conf
        self.vehicle_conf = vehicle_conf
        self.status_msg = "Chưa tải YOLO"

        if YOLO is None:
            self.status_msg = "Thiếu ultralytics (dùng fallback vùng biển)"
            return

        if plate_model_path.exists():
            try:
                self.plate_model = YOLO(str(plate_model_path))
                self.status_msg = f"YOLO biển riêng: {plate_model_path.name}"
            except Exception as exc:
                self.status_msg = f"Lỗi tải plate_best.pt: {exc}"

        try:
            self.vehicle_model = YOLO(vehicle_model_name)
            if self.plate_model is None:
                self.status_msg = f"YOLO xe ({vehicle_model_name}) - lọc chống quảng cáo"
        except Exception:
            if self.plate_model is None:
                self.status_msg = "Không tải được YOLO (chế độ lọc heuristic)"

    @staticmethod
    def _nms_boxes(boxes: list[tuple[int, int, int, int, float]], iou_thresh: float = 0.5):
        boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
        kept = []
        for b in boxes:
            x1, y1, x2, y2, _ = b
            overlap = False
            for kx1, ky1, kx2, ky2, _ in kept:
                ix1, iy1 = max(x1, kx1), max(y1, ky1)
                ix2, iy2 = min(x2, kx2), min(y2, ky2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    union = (x2 - x1) * (y2 - y1) + (kx2 - kx1) * (ky2 - ky1) - inter
                    if union > 0 and inter / union > iou_thresh:
                        overlap = True
                        break
            if not overlap:
                kept.append(b)
        return kept

    def detect(self, frame_bgr: np.ndarray) -> tuple[list[tuple[int, int, int, int, float]], list[tuple[int, int, int, int, str]]]:
        """Trả về:
        - plate_boxes: [(x1, y1, x2, y2, conf), ...]
        - vehicle_boxes: [(x1, y1, x2, y2, label), ...]
        """
        h, w = frame_bgr.shape[:2]
        plate_boxes: list[tuple[int, int, int, int, float]] = []
        vehicle_boxes: list[tuple[int, int, int, int, str]] = []

        # 1) Phát hiện xe để giới hạn vùng tìm biển (giảm nhầm bảng hiệu/quảng cáo)
        if self.vehicle_model is not None:
            try:
                vres = self.vehicle_model(frame_bgr, conf=self.vehicle_conf, verbose=False)[0]
                names = vres.names or {}
                for box in vres.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id in self.vehicle_class_ids:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        label = names.get(cls_id, "vehicle")
                        vehicle_boxes.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2), label))
            except Exception:
                pass

        # 2) Nếu có model biển riêng plate_best.pt -> dùng trực tiếp
        if self.plate_model is not None:
            try:
                pres = self.plate_model(frame_bgr, conf=self.plate_conf, iou=0.45, verbose=False)[0]
                for box in pres.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0])
                    plate_boxes.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2), conf))
                return self._nms_boxes(plate_boxes), vehicle_boxes
            except Exception:
                pass

        # 3) Fallback khi chưa có plate_best.pt: tìm vùng có tỷ lệ giống biển số bên trong xe (hoặc toàn ảnh nếu ảnh crop sát biển)
        search_regions = [(0, 0, w, h, False)]
        if vehicle_boxes:
            search_regions = [(vx1, vy1, vx2, vy2, True) for vx1, vy1, vx2, vy2, _ in vehicle_boxes]

        for sx1, sy1, sx2, sy2, from_vehicle in search_regions:
            roi = frame_bgr[sy1:sy2, sx1:sx2]
            if roi.size == 0:
                continue
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            sobel_x = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
            _, th = cv2.threshold(sobel_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 3))
            closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
            cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for c in cnts:
                x, y, bw, bh = cv2.boundingRect(c)
                if bw < 45 or bh < 18:
                    continue
                ratio = bw / float(bh)
                if not (1.1 <= ratio <= 5.5):
                    continue
                # Nếu tìm trong xe, bỏ qua vùng quá lớn (dễ là kính/cửa)
                if from_vehicle and (bw > (sx2 - sx1) * 0.85 or bh > (sy2 - sy1) * 0.55):
                    continue
                plate_boxes.append((sx1 + x, sy1 + y, sx1 + x + bw, sy1 + y + bh, 0.5))

        # Nếu ảnh đầu vào đã là ảnh chụp cận cảnh 1-2 biển số
        if not plate_boxes and w <= 1200 and h <= 800:
            plate_boxes.append((0, 0, w, h, 0.45))

        return self._nms_boxes(plate_boxes), vehicle_boxes
