import csv
import hashlib
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except ImportError:
    tk = filedialog = messagebox = None

import cv2
import numpy as np
from PIL import Image

try:
    from PIL import ImageTk
except Exception:
    ImageTk = None

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CROPS_DIR = DATA_DIR / "crops"
CROPS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR = BASE_DIR / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "bien_so_vn.db"

DEBUG = os.environ.get("BIENSO_DEBUG", "0") == "1"   # đặt BIENSO_DEBUG=1 để in log OCR chi tiết
COUNT_REPEAT_IMAGES = False  # False: quét lại cùng một ảnh không tăng "xác nhận" thêm lần nữa


def _dbg(*args):
    if DEBUG:
        print("[DBG]", *args)

TESS_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
try:
    import config as cfg
    TESS_CMD = getattr(cfg, "TESSERACT_CMD", TESS_CMD)
except Exception:
    pass

try:
    import pytesseract
    if Path(TESS_CMD).exists():
        pytesseract.pytesseract.tesseract_cmd = TESS_CMD
except Exception:
    pytesseract = None

rapid_ocr = None
try:
    from rapidocr_onnxruntime import RapidOCR
    rapid_ocr = RapidOCR()
except Exception as e:
    print("[WARN] RapidOCR not available:", e)
    rapid_ocr = None

def _load_yolo(label, paths):
    try:
        from ultralytics import YOLO
    except Exception as e:
        print(f"[WARN] Chưa cài ultralytics, bỏ qua model {label}:", e)
        return None
    for p in paths:
        if not (Path(p).exists() or p == "yolov8n.pt"):
            continue
        try:
            model = YOLO(p)
            print(f"[OK] Đã tải model {label}: {p}")
            return model
        except Exception as e:
            print(f"[WARN] Lỗi tải model {label} từ {p}:", e)
    print(f"[WARN] Không tải được model {label}")
    return None


veh_model = _load_yolo("xe", [str(BASE_DIR / "yolov8n.pt"), "yolov8n.pt"])
_plate_pt = BASE_DIR / "models" / "plate_best.pt"
plate_model = _load_yolo("biển số", [str(_plate_pt)]) if _plate_pt.exists() else None
if plate_model is None and not _plate_pt.exists():
    print("[WARN] Không thấy models/plate_best.pt")

VEH_MAP = {2: "Ô tô", 3: "Xe máy", 5: "Xe khách", 7: "Xe tải"}
DIPLO_PLATE_RE = re.compile(r"^(\d{2})(\d{2,3})(NG|QT|CV|NN|HC|CD|LD|DA|MD|RM)(\d{2,3})$")

AD_KEYWORDS = (
    "EPGO", "BIENSO", "XEMAY", "NGUYENDECAL", "ZALO", "FACEBOOK", "HTTP", "WWW", "COM", "VN",
    "QUANGCAO", "DICHVU", "HOTLINE", "GIAO", "SHIP",
)


def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS captures (
                id TEXT PRIMARY KEY,
                plate TEXT UNIQUE,
                color TEXT,
                vehicle_type TEXT,
                source_type TEXT DEFAULT 'Ảnh',
                confidence INTEGER DEFAULT 80,
                count INTEGER DEFAULT 1,
                crop_path TEXT,
                frame_path TEXT,
                updated_at TEXT,
                day_key TEXT,
                watched INTEGER DEFAULT 0
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS capture_events (
                event_id TEXT PRIMARY KEY,
                plate TEXT NOT NULL,
                color TEXT,
                vehicle_type TEXT,
                source_type TEXT DEFAULT 'Ảnh',
                confidence INTEGER DEFAULT 80,
                crop_path TEXT,
                frame_path TEXT,
                captured_at TEXT,
                day_key TEXT,
                watched INTEGER DEFAULT 0
            )
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_events_plate ON capture_events(plate)")


def delete_record(record_id: str):
    with sqlite3.connect(DB_PATH) as con:
        row = con.execute("SELECT plate, crop_path, frame_path FROM captures WHERE id=?", (record_id,)).fetchone()
        plate = row[0] if row else None
        event_rows = con.execute("SELECT crop_path, frame_path FROM capture_events WHERE plate=?", (plate,)).fetchall() if plate else []
        con.execute("DELETE FROM captures WHERE id=?", (record_id,))
        if plate:
            con.execute("DELETE FROM capture_events WHERE plate=?", (plate,))
    paths = []
    if row:
        paths.extend(row[1:])
    for er in event_rows:
        paths.extend(er)
    for cp in paths:
        if cp:
            p = Path(cp)
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


def clean_alnum(raw: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (raw or "").upper())


def is_ad_text(raw: str) -> bool:
    s = clean_alnum(raw)
    if not s:
        return True
    return any(k in s for k in AD_KEYWORDS)


# ---------------- Chuẩn hoá & kiểm tra biển số ----------------
# Không ánh xạ B->8 ở mã tỉnh nữa (lỗi cũ: "9B139.39" bị đọc thành "98-I 3939")
PROV_FIX = {"O": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5"}
TAIL_FIX = {"O": "0", "Q": "0", "D": "0", "C": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}


def _is_full_plate(plate: str) -> bool:
    """Biển đủ chữ số: 2 số tỉnh + 5 số đuôi (vd 51F-970.22 có 7 chữ số)."""
    return len(re.sub(r"\D", "", plate)) >= 7


def _fix_prov(two: str):
    p = "".join(PROV_FIX.get(c, c) for c in two)
    return p if p.isdigit() and 10 <= int(p) <= 99 else None


def _fix_tail(t: str):
    d = "".join(TAIL_FIX.get(c, c) for c in t)
    return d if d.isdigit() else None


def _format_plate(prov: str, series: str, tail: str) -> str:
    if len(tail) == 5:
        return f"{prov}{series}-{tail[:3]}.{tail[3:]}"
    return f"{prov}-{series} {tail}"


def parse_one_line(raw: str):
    """Biển 1 dòng (ô tô): 2 số tỉnh + 1-2 chữ + 4-5 số. Series không chứa chữ số."""
    s = clean_alnum(raw)
    if len(s) < 6 or is_ad_text(s):
        return None
    prov = _fix_prov(s[:2])
    if prov is None:
        return None
    m = re.fullmatch(r"([A-Z]{1,2})([A-Z0-9]{4,5})", s[2:])
    if not m:
        return None
    tail = _fix_tail(m.group(2))
    return (prov, m.group(1), tail) if tail else None


def two_line_plate(top_raw: str, bottom_raw: str) -> str:
    """Biển xe máy 2 dòng: dòng trên = 2 số tỉnh + series (vd F1), dòng dưới = 4-5 số."""
    top = clean_alnum(top_raw)
    if not (3 <= len(top) <= 5) or is_ad_text(top):
        return ""
    prov = _fix_prov(top[:2])
    if prov is None:
        return ""
    rest = top[2:]
    if len(rest) == 2 and rest[1] in "IL":      # "F1" hay bị đọc thành "FI" / "FL"
        rest = rest[0] + "1"
    m = re.fullmatch(r"([A-Z]{1,2})([1-9]?)", rest)
    if not m:
        return ""
    # Xe máy 1 chữ cái mà không có số (vd "F" thay cho "F1") là OCR bị thiếu ký tự -> bỏ
    if len(m.group(1)) == 1 and not m.group(2):
        return ""
    tail = _fix_tail(clean_alnum(bottom_raw))
    if not tail or len(tail) != 5:          # biển xe máy chuẩn luôn có 5 số (xxx.xx)
        return ""
    return _format_plate(prov, m.group(1) + m.group(2), tail)


def normalize_and_clamp_vn_plate(raw_compact: str) -> str:
    s = clean_alnum(raw_compact)
    if len(s) < 6 or is_ad_text(s):
        return ""
    m_diplo = DIPLO_PLATE_RE.match(s)
    if m_diplo:
        a, b, c, d = m_diplo.groups()
        return f"{a}-{b} {c}-{d}"
    parsed = parse_one_line(s)
    return _format_plate(*parsed) if parsed else ""


def format_vn_plate(s: str) -> str:
    """Dùng khi người dùng tự sửa biển. Nếu gõ dạng 69F1..., giữ nguyên chữ số series."""
    s = clean_alnum(s)
    m = re.fullmatch(r"(\d{2})([A-Z]{1,2}[1-9])(\d{5})", s)
    if m:
        return _format_plate(m.group(1), m.group(2), m.group(3))
    parsed = parse_one_line(s)
    return _format_plate(*parsed) if parsed else s


def update_plate_record(record_id: str, new_plate_raw: str) -> tuple[bool, str]:
    new_plate = format_vn_plate(clean_alnum(new_plate_raw)) or clean_alnum(new_plate_raw)
    if not new_plate:
        return False, "Biển số không hợp lệ."

    with sqlite3.connect(DB_PATH) as con:
        cur = con.execute("SELECT plate, count FROM captures WHERE id=?", (record_id,))
        row = cur.fetchone()
        if not row:
            return False, "Không tìm thấy bản ghi."
        old_plate, old_count = row[0], int(row[1] or 1)
        if old_plate == new_plate:
            return True, new_plate

        dup = con.execute(
            "SELECT id, count FROM captures WHERE plate=? AND id<>?",
            (new_plate, record_id),
        ).fetchone()
        if dup:
            dup_id, dup_count = dup[0], int(dup[1] or 1)
            con.execute("UPDATE captures SET count=? WHERE id=?", (dup_count + old_count, dup_id))
            con.execute("UPDATE capture_events SET plate=? WHERE plate=?", (new_plate, old_plate))
            con.execute("DELETE FROM captures WHERE id=?", (record_id,))
        else:
            con.execute("UPDATE captures SET plate=? WHERE id=?", (new_plate, record_id))
            con.execute("UPDATE capture_events SET plate=? WHERE plate=?", (new_plate, old_plate))

    return True, new_plate


def trim_border(crop: np.ndarray, ratio_x: float = 0.04, ratio_y: float = 0.03) -> np.ndarray:
    h, w = crop.shape[:2]
    px, py = int(w * ratio_x), int(h * ratio_y)
    if w - 2 * px < 20 or h - 2 * py < 12:
        return crop
    return crop[py : h - py, px : w - px]


def sharpness_score(crop: np.ndarray) -> float:
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def detect_color(crop: np.ndarray) -> str:
    if crop is None or crop.size == 0:
        return "Trắng"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v_mean = float(np.mean(hsv[:, :, 2]))
    s_mean = float(np.mean(hsv[:, :, 1]))

    if v_mean < 85 and s_mean < 95:
        return "Đen"

    mask = (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 65)
    if np.mean(mask) < 0.28:
        return "Trắng" if v_mean >= 110 else "Đen"

    h = hsv[:, :, 0][mask]
    scores = {
        "Vàng": float(np.mean((h >= 16) & (h <= 36))),
        "Xanh": float(np.mean((h >= 92) & (h <= 132))),
        "Xanh lá": float(np.mean((h >= 37) & (h <= 88))),
        "Đỏ": float(np.mean((h <= 8) | (h >= 172))),
    }
    k, v = max(scores.items(), key=lambda x: x[1])
    if k == "Đỏ" and v < 0.62:
        return "Trắng" if v_mean >= 110 else "Đen"
    return k if v > 0.50 else ("Trắng" if v_mean >= 110 else "Đen")


def _ocr_line_tess(crop: np.ndarray) -> tuple[str, float]:
    if pytesseract is None or crop.size == 0:
        return "", 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale = max(2.0, min(3.5, 240.0 / max(w, 1)))
    up = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for img, psm in ((up, 7), (cv2.bitwise_not(up), 7), (up, 6)):
        try:
            cfg = f"--oem 3 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-"
            txt = pytesseract.image_to_string(img, config=cfg)
            cleaned = clean_alnum(txt)
            if len(cleaned) >= 6 and not is_ad_text(cleaned):
                return cleaned, 0.65
        except Exception:
            continue
    return "", 0.0


def _rapid_items(img) -> list:
    """Các mảnh chữ RapidOCR đọc được, kèm toạ độ để ghép thành dòng."""
    if rapid_ocr is None or img is None or img.size == 0:
        return []
    try:
        res, _ = rapid_ocr(img)
    except Exception:
        return []
    items = []
    for it in res or []:
        score = float(it[2]) if len(it) > 2 else 0.7
        txt = clean_alnum(it[1])
        if score < 0.55 or not txt or is_ad_text(txt):
            continue
        xs = [p[0] for p in it[0]]
        ys = [p[1] for p in it[0]]
        items.append({"t": txt, "s": score, "x1": min(xs), "x2": max(xs), "y1": min(ys), "y2": max(ys)})
    return items


def _group_rows(items: list) -> list:
    """Gom các mảnh chữ cùng một dòng theo toạ độ y, sắp từ trên xuống dưới."""
    rows = []
    for it in sorted(items, key=lambda i: (i["y1"] + i["y2"]) / 2):
        cy, hh = (it["y1"] + it["y2"]) / 2, it["y2"] - it["y1"]
        for row in rows:
            if abs(cy - row["cy"]) <= 0.5 * max(hh, row["h"]):
                row["items"].append(it)
                row["h"] = max(row["h"], hh)
                break
        else:
            rows.append({"cy": cy, "h": hh, "items": [it]})
    return [sorted(r["items"], key=lambda i: i["x1"]) for r in rows]


def _row_variants(items: list) -> list:
    """Ghép các mảnh trong một dòng.
    RapidOCR đôi khi tách hai mảnh chồng lên nhau và ký tự ở chỗ chồng bị lặp
    (vd '51F-9' + '970.22' -> '51F9970...' lặp số 9). Nên thử cả bản ghép thường
    và bản bỏ ký tự cuối của mảnh trước khi nó chồng lên mảnh sau."""
    plain = "".join(i["t"] for i in items)
    dedup = ""
    for idx, it in enumerate(items):
        t = it["t"]
        char_w = (it["x2"] - it["x1"]) / max(len(t), 1)
        if idx + 1 < len(items) and len(t) > 1 and items[idx + 1]["x1"] < it["x2"] - 0.3 * char_w:
            t = t[:-1]
        dedup += t
    return [plain] if dedup == plain else [plain, dedup]


def _read_lines(img) -> list:
    """Danh sách dòng chữ từ trên xuống: [(các biến thể chuỗi, điểm trung bình), ...]."""
    items = _rapid_items(img)
    if items:
        return [(_row_variants(row), sum(i["s"] for i in row) / len(row)) for row in _group_rows(items)]
    txt, sc = _ocr_line_tess(img)
    return [([txt], sc)] if txt else []


def _pad_plate(img: np.ndarray) -> np.ndarray:
    """Thêm viền cùng màu nền biển. RapidOCR hay bỏ sót ký tự sát mép khi crop sát biển."""
    h, w = img.shape[:2]
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, img.shape[2])
    color = tuple(int(c) for c in np.median(border, axis=0))
    p = max(10, int(0.12 * min(h, w)))
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=color)


def _dot_alternatives(plate: str):
    """Biển ô tô có dấu chấm tròn nhỏ giữa series và dãy số (vd 30F·256.58).
    OCR hay đọc dấu đó thành chữ C/O/Q nên thành series 2 chữ (30FC). Trả về biển đã bỏ chữ đó, hoặc None."""
    m = re.fullmatch(r"(\d{2})([A-Z])([COQ])-(\d{3}\.\d{2})", plate)
    return f"{m.group(1)}{m.group(2)}-{m.group(4)}" if m else None


def ocr_plate_flexible(crop: np.ndarray):
    """Trả về (biển số, độ tin cậy, có kết quả hay không, bố cục '1 dòng' / '2 dòng')."""
    if crop is None or crop.size == 0:
        return "", 0, False, ""
    h, w = crop.shape[:2]
    if w < 36 or h < 18:
        return "", 0, False, ""

    ratio_y = 0.12 if (w / max(h, 1)) > 2.8 else 0.03
    inner = trim_border(crop, ratio_x=0.04, ratio_y=ratio_y)
    ih, iw = inner.shape[:2]
    aspect = iw / max(ih, 1)

    # Ba lượt OCR, lượt có viền đáng tin nhất (RapidOCR bỏ sót ký tự sát mép khi không có viền);
    # lượt CLAHE hay đọc biểu tượng tròn trên biển thành chữ "C" nên được ưu tiên thấp nhất.
    padded = _pad_plate(inner)
    gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(up)
    passes = [
        (_read_lines(padded), 1.00),
        (_read_lines(inner), 0.92),
        (_read_lines(cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)), 0.85),
    ]

    cands = []  # ((mức ưu tiên, số chữ số, điểm), biển, bố cục, chỉ số lượt OCR)
    for pi, (lines, mult) in enumerate(passes):
        for variants, sc in lines:                       # biển 1 dòng
            for v in variants:
                plate = normalize_and_clamp_vn_plate(v)
                if plate:
                    options = [(plate, 0.9)]
                    alt = _dot_alternatives(plate)
                    if alt:                              # ưu tiên bản bỏ chữ giả (dấu chấm)
                        options = [(alt, 1.0), (plate, 0.9)]
                    for p, wgt in options:
                        prio = 2 if _is_full_plate(p) else 1
                        cands.append(((prio, len(re.sub(r"\D", "", p)), sc * mult * wgt), p, "1 dòng", pi))
        if 0.8 <= aspect <= 2.3:                         # biển 2 dòng (xe máy): chỉ khi khung có tỷ lệ xe máy
            for (v1, s1), (v2, s2) in zip(lines, lines[1:]):
                for t1 in v1[:2]:
                    for t2 in v2[:2]:
                        plate = two_line_plate(t1, t2)
                        if plate:
                            cands.append(((3, len(re.sub(r"\D", "", plate)), (s1 + s2) / 2 * mult), plate, "2 dòng", pi))

    if not cands:
        _dbg("không đọc được biển; các dòng OCR =", [v for vs, _ in passes[0][0] for v in vs])
        return "", 0, False, ""

    # Biển nào được nhiều lượt OCR cùng đọc ra thì đáng tin hơn
    votes: dict[str, set] = {}
    for _, plate, _, pi in cands:
        votes.setdefault(plate, set()).add(pi)
    cands.sort(key=lambda c: (c[0][0], c[0][1], len(votes[c[1]]), c[0][2]), reverse=True)
    best_key, best_plate, layout, _ = cands[0]
    conf = int(min(99, max(50, best_key[2] * 100)))
    if not _is_full_plate(best_plate):
        conf = min(conf, 70)     # đuôi chưa đủ 5 số: có thể đọc thiếu, không cho tin cậy cao
    return best_plate, conf, True, layout


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _extract_candidates(frame: np.ndarray, veh_boxes=None):
    h, w = frame.shape[:2]
    frame_area = max(1, h * w)
    raw_boxes = []

    if plate_model is not None:
        try:
            res_p = plate_model.predict(frame, verbose=False, conf=0.30)[0]
            for b in res_p.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, b[:4])
                bw, bh = x2 - x1, y2 - y1
                if bw < 28 or bh < 16:
                    continue
                px, py = int(bw * 0.18), int(bh * 0.22)
                box = (max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py))
                if ((box[2] - box[0]) * (box[3] - box[1])) < frame_area * 0.55:
                    raw_boxes.append(box)
        except Exception as e:
            print("[WARN] plate_model predict error:", e)

    boxes = []
    for box in raw_boxes:
        if all(_iou(box, prev) < 0.45 for prev in boxes):
            boxes.append(box)

    if not boxes and veh_boxes:
        for (vx1, vy1, vx2, vy2, _vtype) in veh_boxes[:6]:
            vh = vy2 - vy1
            sub = (vx1, vy1 + int(vh * 0.35), vx2, vy2)
            if sub[3] > sub[1] + 24 and all(_iou(sub, prev) < 0.50 for prev in boxes):
                boxes.append(sub)

    if not boxes:
        boxes.append((0, 0, w, h))

    return boxes


def _match_vehicle_type(box, veh_boxes, default_type: str) -> str:
    if not veh_boxes:
        return default_type
    bx1, by1, bx2, by2 = box
    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    for (vx1, vy1, vx2, vy2, vtype) in veh_boxes:
        if vx1 <= cx <= vx2 and vy1 <= cy <= vy2:
            return vtype
    best_type = default_type
    best_iou = 0.0
    for (vx1, vy1, vx2, vy2, vtype) in veh_boxes:
        score = _iou(box, (vx1, vy1, vx2, vy2))
        if score > best_iou:
            best_iou = score
            best_type = vtype
    return best_type


def _expand_box(box, w: int, h: int, px: float = 0.22, py: float = 0.28):
    x1, y1, x2, y2 = box
    dx, dy = int((x2 - x1) * px), int((y2 - y1) * py)
    return (max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy))


def analyze_frame(frame: np.ndarray):
    veh_count = 0
    veh_type = "Không rõ xe"
    veh_boxes = []
    if veh_model is not None:
        try:
            res_v = veh_model.predict(frame, verbose=False, classes=[2, 3, 5, 7], conf=0.28)[0]
            veh_count = len(res_v.boxes)
            if veh_count > 0:
                boxes_xy = res_v.boxes.xyxy.cpu().numpy()
                cls_ids = res_v.boxes.cls.cpu().numpy()
                for b, c in zip(boxes_xy, cls_ids):
                    x1, y1, x2, y2 = map(int, b[:4])
                    veh_boxes.append((x1, y1, x2, y2, VEH_MAP.get(int(c), "Phương tiện")))
                veh_type = veh_boxes[0][4]
        except Exception as e:
            print("[WARN] veh_model predict error:", e)

    h, w = frame.shape[:2]
    boxes = _extract_candidates(frame, veh_boxes=veh_boxes)
    detections = []
    accepted_boxes = []

    fh, fw = frame.shape[:2]

    def _read(box):
        """Đọc khung; nếu chưa đủ số thì thử khung nới rộng. Trả về (biển, conf, bố cục, khung đã dùng)."""
        best = None
        for b in dict.fromkeys([box, _expand_box(box, fw, fh)]):   # bỏ khung trùng
            x1, y1, x2, y2 = b
            plate, conf, ok, layout = ocr_plate_flexible(frame[y1:y2, x1:x2])
            if not ok or conf < 58:
                continue
            key = (_is_full_plate(plate), conf)
            if best is None or key > best[0]:
                best = (key, plate, conf, layout, b)
            if key[0] and conf >= 80:
                break
        return None if best is None else best[1:]

    def _add(box, res):
        plate, conf, layout = res
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        vtype = _match_vehicle_type(box, veh_boxes, veh_type)
        if vtype == "Không rõ xe" and layout == "2 dòng":
            vtype = "Xe máy"          # biển 2 dòng gần như luôn là xe máy
        accepted_boxes.append(box)
        detections.append({
            "box": box,
            "plate": plate,
            "color": detect_color(crop),
            "vehicle_type": vtype,
            "confidence": conf,
            "sharpness": sharpness_score(crop),
            "crop": crop.copy(),
        })

    for box in boxes[:12]:
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            continue
        if any(_iou(box, ab) >= 0.45 for ab in accepted_boxes):
            continue
        res = _read(box)
        if res is None:
            _dbg("khung không đọc được:", box)
            continue
        _add(res[3], res[:3])

    # Dự phòng: các khung của model không đọc được thì thử đọc toàn ảnh
    full = (0, 0, w, h)
    if not detections and all(_iou(full, b) < 0.9 for b in boxes):
        res = _read(full)
        if res is not None:
            _add(res[3], res[:3])
    return veh_count, detections


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Biển Số AI - Nhận diện biển số xe Việt Nam")
        self.root.geometry("1360x840")
        self.root.minsize(1080, 720)
        self.root.configure(bg="#0B1220")
        init_db()

        self.tab = "detect"
        self.media_mode = "image"
        self.file_path = ""
        self.cap = None
        self.fps_ms = 33
        self.running = False
        self.stopping = False

        self.ai_lock = threading.Lock()
        self.latest_frame = None
        self.latest_veh_count = 0
        self.latest_dets = []
        self.session_ids = set()
        self.counted_keys = set()
        self._last_refresh = 0.0

        self.video_buffer = {}
        self.last_saved_ts = {}

        self.selected_hist_id = None
        self.canvas_tk = None
        self.preview_tk = None
        self.thumb_refs = []

        self._build_ui()
        self._refresh_all()
        self._show_model_status()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        side = tk.Frame(self.root, bg="#0F172A", width=215, padx=14, pady=18)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        tk.Label(side, text="BIỂN SỐ AI", bg="#0F172A", fg="#F8FAFC", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        tk.Label(side, text="Nhận diện biển số xe Việt Nam", bg="#0F172A", fg="#64748B", font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 22))

        self.btn_nav_detect = tk.Button(side, text="Nhận diện", font=("Segoe UI", 11, "bold"), relief="flat", anchor="w", padx=14, pady=12, command=lambda: self._switch_tab("detect"))
        self.btn_nav_detect.pack(fill="x", pady=4)
        self.btn_nav_hist = tk.Button(side, text="Lịch sử", font=("Segoe UI", 11, "bold"), relief="flat", anchor="w", padx=14, pady=12, command=lambda: self._switch_tab("history"))
        self.btn_nav_hist.pack(fill="x", pady=4)

        engine_txt = "AI: RapidOCR" if rapid_ocr is not None else "AI: Tesseract"
        tk.Label(side, text=engine_txt, bg="#0F172A", fg="#64748B", font=("Segoe UI", 9)).pack(side="bottom", anchor="w")

        main = tk.Frame(self.root, bg="#0B1220", padx=18, pady=14)
        main.pack(side="left", fill="both", expand=True)

        hdr = tk.Frame(main, bg="#0B1220")
        hdr.pack(fill="x", pady=(0, 12))
        self.lbl_page_title = tk.Label(hdr, text="Nhận diện biển số", bg="#0B1220", fg="#F8FAFC", font=("Segoe UI", 19, "bold"))
        self.lbl_page_title.pack(side="left")

        self.pills_frame = tk.Frame(hdr, bg="#0B1220")
        self.pills_frame.pack(side="right")
        self.pill_veh = self._pill(self.pills_frame, "0 Xe trong khung")
        self.pill_plate = self._pill(self.pills_frame, "0 Biển trong khung")
        self.pill_sess = self._pill(self.pills_frame, "0 Bắt được phiên này")
        self.pill_day = self._pill(self.pills_frame, "0 Hôm nay")

        self.search_frame = tk.Frame(hdr, bg="#0B1220")
        tk.Button(self.search_frame, text="TÌM", bg="#1E293B", fg="#E2E8F0", font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=7, command=self._render_history).pack(side="left", padx=(0, 6))
        self.entry_search = tk.Entry(self.search_frame, bg="#1E293B", fg="#E2E8F0", insertbackground="#E2E8F0", relief="flat", width=24, font=("Segoe UI", 10))
        self.entry_search.pack(side="left", ipady=7, padx=(0, 8))
        self.entry_search.bind("<Return>", lambda _e: self._render_history())
        tk.Button(self.search_frame, text="CSV TỪNG BIỂN", bg="#2563EB", fg="#FFFFFF", font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=7, command=self._export_csv_each_plate).pack(side="left", padx=(0, 6))
        tk.Button(self.search_frame, text="CSV TỔNG", bg="#0F766E", fg="#FFFFFF", font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=7, command=self._export_csv_summary).pack(side="left")

        self.page_detect = tk.Frame(main, bg="#0B1220")
        self.page_detect.pack(fill="both", expand=True)

        mode_bar = tk.Frame(self.page_detect, bg="#0B1220")
        mode_bar.pack(side="top", fill="x", pady=(0, 10))
        self.btn_m_img = tk.Button(mode_bar, text="ẢNH", font=("Segoe UI", 10, "bold"), relief="flat", padx=14, pady=7, command=lambda: self._set_media("image"))
        self.btn_m_vid = tk.Button(mode_bar, text="VIDEO", font=("Segoe UI", 10, "bold"), relief="flat", padx=14, pady=7, command=lambda: self._set_media("video"))
        self.btn_m_cam = tk.Button(mode_bar, text="WEBCAM", font=("Segoe UI", 10, "bold"), relief="flat", padx=14, pady=7, command=lambda: self._set_media("webcam"))
        for b in (self.btn_m_img, self.btn_m_vid, self.btn_m_cam):
            b.pack(side="left", padx=(0, 8))

        file_bar = tk.Frame(self.page_detect, bg="#0B1220")
        file_bar.pack(side="top", fill="x", pady=(0, 12))
        self.entry_path = tk.Entry(file_bar, bg="#1E293B", fg="#E2E8F0", insertbackground="#E2E8F0", relief="flat", font=("Segoe UI", 10))
        self.entry_path.pack(side="left", fill="x", expand=True, ipady=9, padx=(0, 10))
        self.btn_pick = tk.Button(file_bar, text="CHỌN FILE", bg="#2563EB", fg="#FFFFFF", font=("Segoe UI", 10, "bold"), relief="flat", padx=20, pady=9, command=self._choose_file)
        self.btn_pick.pack(side="right")

        bottom = tk.Frame(self.page_detect, bg="#0B1220", pady=10)
        bottom.pack(side="bottom", fill="x")
        self.btn_start = tk.Button(bottom, text="BẮT ĐẦU", bg="#22C55E", fg="#052E16", font=("Segoe UI", 13, "bold"), relief="flat", padx=52, pady=12, command=self.start)
        self.btn_start.pack(side="left", padx=(0, 12))
        self.btn_stop = tk.Button(bottom, text="DỪNG", bg="#EF4444", fg="#FFFFFF", font=("Segoe UI", 13, "bold"), relief="flat", padx=36, pady=12, state="disabled", command=self.stop)
        self.btn_stop.pack(side="left", padx=(0, 18))
        self.lbl_status = tk.Label(bottom, text="Sẵn sàng.", bg="#0B1220", fg="#94A3B8", font=("Segoe UI", 11))
        self.lbl_status.pack(side="left")

        split = tk.Frame(self.page_detect, bg="#0B1220")
        split.pack(side="top", fill="both", expand=True)
        split.columnconfigure(0, weight=7)
        split.columnconfigure(1, weight=3)
        split.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(split, bg="#111827", highlightthickness=1, highlightbackground="#1F2937")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        caught_panel = tk.Frame(split, bg="#111827", padx=12, pady=12, highlightbackground="#1F2937", highlightthickness=1)
        caught_panel.grid(row=0, column=1, sticky="nsew")
        c_hdr = tk.Frame(caught_panel, bg="#111827")
        c_hdr.pack(fill="x", pady=(0, 8))
        tk.Label(c_hdr, text="Biển đã bắt", bg="#111827", fg="#F8FAFC", font=("Segoe UI", 12, "bold")).pack(side="left")
        self.lbl_caught_cnt = tk.Label(c_hdr, text="0 thẻ", bg="#111827", fg="#94A3B8", font=("Segoe UI", 10))
        self.lbl_caught_cnt.pack(side="right")
        self.caught_list = tk.Frame(caught_panel, bg="#111827")
        self.caught_list.pack(fill="both", expand=True)

        # --- Trang Lịch sử ---
        self.page_hist = tk.Frame(main, bg="#0B1220")
        self.page_hist.columnconfigure(0, weight=6)
        self.page_hist.columnconfigure(1, weight=4)
        self.page_hist.rowconfigure(0, weight=1)

        hist_left = tk.Frame(self.page_hist, bg="#111827", padx=12, pady=12, highlightbackground="#1F2937", highlightthickness=1)
        hist_left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.lbl_hist_total = tk.Label(hist_left, text="0 lần bắt được", bg="#111827", fg="#94A3B8", font=("Segoe UI", 10))
        self.lbl_hist_total.pack(anchor="w", pady=(0, 8))

        h_canvas = tk.Canvas(hist_left, bg="#111827", highlightthickness=0)
        h_scroll = tk.Scrollbar(hist_left, orient="vertical", command=h_canvas.yview)
        self.hist_rows_frame = tk.Frame(h_canvas, bg="#111827")
        self.hist_rows_frame.bind("<Configure>", lambda _e: h_canvas.configure(scrollregion=h_canvas.bbox("all")))
        h_canvas.create_window((0, 0), window=self.hist_rows_frame, anchor="nw")
        h_canvas.configure(yscrollcommand=h_scroll.set)
        h_canvas.pack(side="left", fill="both", expand=True)
        h_scroll.pack(side="right", fill="y")

        hist_right_outer = tk.Frame(self.page_hist, bg="#111827", highlightbackground="#1F2937", highlightthickness=1)
        hist_right_outer.grid(row=0, column=1, sticky="nsew")

        r_canvas = tk.Canvas(hist_right_outer, bg="#111827", highlightthickness=0)
        r_scroll = tk.Scrollbar(hist_right_outer, orient="vertical", command=r_canvas.yview)
        hist_right = tk.Frame(r_canvas, bg="#111827", padx=14, pady=12)
        r_win = r_canvas.create_window((0, 0), window=hist_right, anchor="nw")

        def _sync_right(_e=None):
            r_canvas.configure(scrollregion=r_canvas.bbox("all"))
            cw = max(1, r_canvas.winfo_width())
            r_canvas.itemconfigure(r_win, width=cw)

        hist_right.bind("<Configure>", _sync_right)
        r_canvas.bind("<Configure>", _sync_right)
        r_canvas.configure(yscrollcommand=r_scroll.set)
        r_canvas.pack(side="left", fill="both", expand=True)
        r_scroll.pack(side="right", fill="y")

        def _on_mousewheel(event):
            delta = int(-1 * (event.delta / 120)) if event.delta else 0
            if delta:
                r_canvas.yview_scroll(delta, "units")

        r_canvas.bind_all("<MouseWheel>", _on_mousewheel, add="+")

        self.lbl_preview = tk.Label(hist_right, bg="#0B1220", cursor="hand2")
        self.lbl_preview.pack(fill="x", ipady=4)
        self.lbl_preview.bind("<Button-1>", self._open_zoom)
        tk.Label(hist_right, text="Bấm vào ảnh để phóng to", bg="#111827", fg="#64748B", font=("Segoe UI", 9)).pack(anchor="w", pady=(3, 8))

        meta_grid = tk.Frame(hist_right, bg="#111827")
        meta_grid.pack(fill="x")
        self.meta_vals = {}
        for idx, k in enumerate(("Biển số", "Thời gian", "Nguồn", "Màu biển", "Loại xe", "Độ tin cậy", "Số lần xác nhận")):
            tk.Label(meta_grid, text=k, bg="#111827", fg="#94A3B8", font=("Segoe UI", 10)).grid(row=idx, column=0, sticky="w", pady=2)
            v = tk.Label(meta_grid, text="---", bg="#111827", fg="#F8FAFC", font=("Segoe UI", 10, "bold"))
            v.grid(row=idx, column=1, sticky="e", pady=2)
            self.meta_vals[k] = v
        meta_grid.columnconfigure(1, weight=1)

        edit_box = tk.Frame(hist_right, bg="#111827")
        edit_box.pack(fill="x", pady=(10, 0))
        tk.Label(edit_box, text="Sửa biển số", bg="#111827", fg="#94A3B8", font=("Segoe UI", 10)).pack(anchor="w")
        edit_row = tk.Frame(edit_box, bg="#111827")
        edit_row.pack(fill="x", pady=(4, 0))
        self.entry_edit_plate = tk.Entry(
            edit_row,
            bg="#1E293B",
            fg="#F8FAFC",
            insertbackground="#F8FAFC",
            relief="flat",
            font=("Segoe UI", 11, "bold"),
        )
        self.entry_edit_plate.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))
        self.entry_edit_plate.bind("<Return>", lambda _e: self._save_plate_edit())
        tk.Button(
            edit_row,
            text="LƯU SỬA",
            bg="#10B981",
            fg="#052E16",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=6,
            command=self._save_plate_edit,
        ).pack(side="right")

        self.btn_watch = tk.Button(hist_right, text="THEO DÕI BIỂN NÀY", bg="#F59E0B", fg="#0F172A", font=("Segoe UI", 10, "bold"), relief="flat", pady=9, command=self._toggle_watch)
        self.btn_watch.pack(fill="x", pady=(10, 6))
        tk.Button(hist_right, text="XUẤT CSV BIỂN ĐANG CHỌN", bg="#2563EB", fg="#FFFFFF", font=("Segoe UI", 10, "bold"), relief="flat", pady=9, command=self._export_csv_selected_plate).pack(fill="x", pady=(0, 6))
        tk.Button(hist_right, text="XÓA BẢN GHI", bg="#EF4444", fg="#FFFFFF", font=("Segoe UI", 10, "bold"), relief="flat", pady=9, command=self._delete_selected).pack(fill="x")

        self._paint_buttons()

    def _show_model_status(self):
        warns = []
        if veh_model is None:
            warns.append("chưa có model xe (yolov8n.pt) nên không đếm được xe")
        if plate_model is None:
            warns.append("chưa có models/plate_best.pt nên đọc toàn khung, kém chính xác")
        if warns:
            self.lbl_status.configure(text="Cảnh báo: " + "; ".join(warns))

    def _pill(self, parent, text):
        lbl = tk.Label(parent, text=text, bg="#1E293B", fg="#93C5FD", font=("Segoe UI", 9, "bold"), padx=10, pady=5)
        lbl.pack(side="left", padx=4)
        return lbl

    def _paint_buttons(self):
        self.btn_nav_detect.configure(bg="#2563EB" if self.tab == "detect" else "#1E293B", fg="#FFFFFF" if self.tab == "detect" else "#CBD5E1")
        self.btn_nav_hist.configure(bg="#2563EB" if self.tab == "history" else "#1E293B", fg="#FFFFFF" if self.tab == "history" else "#CBD5E1")
        for m, b in (("image", self.btn_m_img), ("video", self.btn_m_vid), ("webcam", self.btn_m_cam)):
            b.configure(bg="#2563EB" if self.media_mode == m else "#1E293B", fg="#FFFFFF" if self.media_mode == m else "#CBD5E1")

    def _switch_tab(self, tab):
        self.tab = tab
        if tab == "detect":
            self.page_hist.pack_forget()
            self.search_frame.pack_forget()
            self.pills_frame.pack(side="right")
            self.page_detect.pack(fill="both", expand=True)
            self.lbl_page_title.configure(text="Nhận diện biển số")
        else:
            self.page_detect.pack_forget()
            self.pills_frame.pack_forget()
            self.search_frame.pack(side="right")
            self.page_hist.pack(fill="both", expand=True)
            self.lbl_page_title.configure(text="Lịch sử")
            self._render_history()
        self._paint_buttons()

    def _set_media(self, mode):
        if self.running:
            return
        self.media_mode = mode
        self._paint_buttons()

    def _choose_file(self):
        if self.running:
            return
        fts = [("Ảnh", "*.jpg *.jpeg *.png *.bmp")] if self.media_mode == "image" else [("Video", "*.mp4 *.avi *.mkv *.mov")]
        p = filedialog.askopenfilename(filetypes=fts)
        if p:
            self.file_path = p
            self.entry_path.delete(0, "end")
            self.entry_path.insert(0, p)
            if self.media_mode == "image":
                img = cv2.imread(p)
                if img is not None:
                    self._draw_canvas(img, [])

    def _set_locked(self, active: bool):
        st = "disabled" if active else "normal"
        self.btn_start.configure(state="disabled" if active else "normal")
        self.btn_stop.configure(state="normal" if active else "disabled")
        for w in (self.btn_m_img, self.btn_m_vid, self.btn_m_cam, self.btn_pick, self.btn_nav_hist):
            w.configure(state=st)

    def start(self):
        if self.running:
            return
        self.running = True
        self.stopping = False
        self.session_ids.clear()
        self.video_buffer.clear()
        with self.ai_lock:
            self.latest_frame = None
            self.latest_veh_count = 0
            self.latest_dets = []
        self._set_locked(True)
        self.lbl_status.configure(text="Đang quét...")

        p = self.entry_path.get().strip() or self.file_path
        if self.media_mode == "image":
            if not p:
                self.stop()
                return
            self.file_path = p
            threading.Thread(target=self._image_worker, daemon=True).start()
            return

        src = 0 if self.media_mode == "webcam" else p
        if self.media_mode == "video" and not src:
            self.stop()
            return
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            self.stop()
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps_ms = max(15, int(1000 / fps)) if fps and fps > 1 else 33
        threading.Thread(target=self._ai_worker, daemon=True).start()
        self._video_loop()

    def stop(self):
        self.stopping = True
        self.running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self._flush_video_buffer()
        self._set_locked(False)
        self._refresh_all()
        self.lbl_status.configure(text="Đã dừng.")

    def _image_worker(self):
        frame = cv2.imread(self.file_path)
        if frame is None:
            self.root.after(0, lambda: self.lbl_status.configure(text="Không mở được ảnh."))
            self.root.after(0, self.stop)
            return
        vc, dets = analyze_frame(frame)
        try:
            img_key = hashlib.sha1(Path(self.file_path).read_bytes()).hexdigest()
        except Exception:
            img_key = self.file_path
        for d in dets:
            k = (img_key, d["plate"])
            if not COUNT_REPEAT_IMAGES and k in self.counted_keys:
                continue
            self.counted_keys.add(k)
            self._save_capture(d, frame, "Ảnh")
        self.root.after(0, lambda: self._finish_image(frame, vc, dets))

    def _finish_image(self, frame, vc, dets):
        self._draw_canvas(frame, dets)
        self._update_pills(vc, len(dets))
        self._refresh_all()
        self.lbl_status.configure(text=f"Đã bắt {len(dets)} biển." if dets else "Không đọc được biển.")
        self.stop()

    def _ai_worker(self):
        while self.running and not self.stopping:
            frame = None
            with self.ai_lock:
                if self.latest_frame is not None:
                    frame = self.latest_frame
                    self.latest_frame = None
            if frame is None:
                time.sleep(0.015)
                continue
            vc, dets = analyze_frame(frame)
            src_label = "Webcam" if self.media_mode == "webcam" else "Video"
            for d in dets:
                self._buffer_video_capture(d, frame, src_label)
            with self.ai_lock:
                self.latest_veh_count = vc
                self.latest_dets = dets
            now = time.time()
            if now - self._last_refresh >= 1.0:   # không vẽ lại thẻ mỗi khung hình
                self._last_refresh = now
                self.root.after(0, self._refresh_all)

    def _video_loop(self):
        if not self.running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.stop()
            self.lbl_status.configure(text="Đã phát hết video.")
            return
        with self.ai_lock:
            self.latest_frame = frame
            vc = self.latest_veh_count
            dets = list(self.latest_dets)
        self._draw_canvas(frame, dets)
        self._update_pills(vc, len(dets))
        self.root.after(self.fps_ms, self._video_loop)

    def _buffer_video_capture(self, det, full_frame, source_type):
        plate = det["plate"]
        if not plate:
            return
        now = time.time()
        if plate in self.last_saved_ts and now - self.last_saved_ts[plate] < 4.0:
            return
        win = self.video_buffer.setdefault("_window", {"start": now, "items": []})
        win["items"].append({"det": det, "frame": full_frame.copy(), "source_type": source_type, "ts": now})
        if len(win["items"]) >= 5 or (now - win["start"]) >= 1.5:
            self._flush_video_window(now)

    def _flush_video_window(self, now: float | None = None):
        win = self.video_buffer.pop("_window", None)
        if not win or not win["items"]:
            return
        items = win["items"]
        votes: dict[str, list[dict]] = {}
        for it in items:
            votes.setdefault(it["det"]["plate"], []).append(it)
        best_plate, group = max(
            votes.items(),
            key=lambda kv: (len(kv[1]), max(x["det"]["sharpness"] for x in kv[1])),
        )
        if len(group) < 2 and len(items) >= 3:
            return
        winner = max(group, key=lambda x: (x["det"]["confidence"], x["det"]["sharpness"]))
        self.last_saved_ts[best_plate] = now or time.time()
        self._save_capture(winner["det"], winner["frame"], winner["source_type"])

    def _flush_video_buffer(self):
        self._flush_video_window(time.time())
        self.video_buffer.clear()

    def _save_capture(self, det, full_frame, source_type):
        plate = det["plate"]
        day_key = time.strftime("%Y-%m-%d")
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        event_id = uuid.uuid4().hex[:12]
        ev_crop = str(CROPS_DIR / f"ev_{event_id}_crop.jpg")
        ev_frame = str(CROPS_DIR / f"ev_{event_id}_frame.jpg")
        cv2.imwrite(ev_crop, det["crop"])
        cv2.imwrite(ev_frame, full_frame)

        with sqlite3.connect(DB_PATH) as con:
            row = con.execute("SELECT id, count, confidence, crop_path, frame_path, watched FROM captures WHERE plate=?", (plate,)).fetchone()
            watched_val = row[5] if row else 0
            con.execute(
                "INSERT INTO capture_events VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (event_id, plate, det["color"], det["vehicle_type"], source_type, det["confidence"], ev_crop, ev_frame, ts, day_key, watched_val),
            )
            if row:
                rid, cnt, old_conf, crop_path, frame_path, _ = row
                old_sharp = sharpness_score(cv2.imread(crop_path)) if crop_path and Path(crop_path).exists() else -1.0
                if det["confidence"] >= old_conf and det["sharpness"] >= old_sharp:
                    crop_path = str(CROPS_DIR / f"{rid}_crop.jpg")
                    frame_path = str(CROPS_DIR / f"{rid}_frame.jpg")
                    cv2.imwrite(crop_path, det["crop"])
                    cv2.imwrite(frame_path, full_frame)
                con.execute(
                    "UPDATE captures SET count=?, color=?, vehicle_type=?, source_type=?, confidence=?, crop_path=?, frame_path=?, updated_at=?, day_key=? WHERE id=?",
                    (cnt + 1, det["color"], det["vehicle_type"], source_type, max(old_conf, det["confidence"]), crop_path, frame_path, ts, day_key, rid),
                )
            else:
                rid = uuid.uuid4().hex[:10]
                crop_path = str(CROPS_DIR / f"{rid}_crop.jpg")
                frame_path = str(CROPS_DIR / f"{rid}_frame.jpg")
                cv2.imwrite(crop_path, det["crop"])
                cv2.imwrite(frame_path, full_frame)
                con.execute(
                    "INSERT INTO captures VALUES (?,?,?,?,?,?,1,?,?,?,?,0)",
                    (rid, plate, det["color"], det["vehicle_type"], source_type, det["confidence"], crop_path, frame_path, ts, day_key),
                )
            self.session_ids.add(rid)

    def _draw_canvas(self, frame, dets):
        disp = frame.copy()
        drawn_boxes = []
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            if any(_iou((x1, y1, x2, y2), b) >= 0.50 for b in drawn_boxes):
                continue
            drawn_boxes.append((x1, y1, x2, y2))
            cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 215, 255), 3)
            label = d["plate"]
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            cv2.rectangle(disp, (x1, max(0, y1 - th - 12)), (x1 + tw + 12, y1), (0, 215, 255), -1)
            cv2.putText(disp, label, (x1 + 6, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 23, 42), 2)

        cw = max(self.canvas.winfo_width(), 320)
        ch = max(self.canvas.winfo_height(), 240)
        pil = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        pil.thumbnail((cw, ch))
        self.canvas_tk = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.canvas_tk, anchor="center")

    def _update_pills(self, veh_count, plate_count):
        day_key = time.strftime("%Y-%m-%d")
        with sqlite3.connect(DB_PATH) as con:
            day_cnt = con.execute("SELECT COALESCE(SUM(count),0) FROM captures WHERE day_key=?", (day_key,)).fetchone()[0]
        self.pill_veh.configure(text=f"{veh_count} Xe trong khung")
        self.pill_plate.configure(text=f"{plate_count} Biển trong khung")
        self.pill_sess.configure(text=f"{len(self.session_ids)} Bắt được phiên này")
        self.pill_day.configure(text=f"{day_cnt} Hôm nay")

    def _refresh_all(self):
        self._render_caught_cards()
        if self.tab == "history":
            self._render_history()

    def _render_caught_cards(self):
        for w in self.caught_list.winfo_children():
            w.destroy()
        self.thumb_refs.clear()

        with sqlite3.connect(DB_PATH) as con:
            rows = con.execute(
                "SELECT id, plate, color, vehicle_type, count, crop_path, watched FROM captures ORDER BY updated_at DESC LIMIT 8"
            ).fetchall()

        self.lbl_caught_cnt.configure(text=f"{len(rows)} thẻ")
        for rid, plate, color, veh, cnt, crop_path, watched in rows:
            card = tk.Frame(
                self.caught_list,
                bg="#172033",
                padx=10,
                pady=8,
                highlightbackground="#EF4444" if watched else "#293548",
                highlightthickness=2 if watched else 1,
            )
            card.pack(fill="x", pady=4)

            p = Path(crop_path) if crop_path else None
            if p and p.exists():
                im = Image.open(p).resize((92, 46))
                tk_im = ImageTk.PhotoImage(im)
                self.thumb_refs.append(tk_im)
                tk.Label(card, image=tk_im, bg="#172033").pack(side="left", padx=(0, 10))

            info = tk.Frame(card, bg="#172033")
            info.pack(side="left", fill="both", expand=True)
            title = f"{plate}  [CẢNH BÁO]" if watched else plate
            tk.Label(info, text=title, bg="#172033", fg="#FCA5A5" if watched else "#F8FAFC", font=("Segoe UI", 12, "bold")).pack(anchor="w")
            badges = tk.Frame(info, bg="#172033")
            badges.pack(anchor="w", pady=2)
            tk.Label(badges, text=color, bg="#334155", fg="#F8FAFC", font=("Segoe UI", 8, "bold"), padx=6, pady=1).pack(side="left")
            tk.Label(info, text=veh, bg="#172033", fg="#94A3B8", font=("Segoe UI", 9)).pack(anchor="w")
            tk.Label(info, text=f"ĐÃ LƯU · xác nhận {cnt} lần", bg="#172033", fg="#22C55E", font=("Segoe UI", 8, "bold")).pack(anchor="w")

    def _render_history(self):
        for w in self.hist_rows_frame.winfo_children():
            w.destroy()
        q = self.entry_search.get().strip().upper()
        sql = "SELECT id, plate, color, vehicle_type, source_type, confidence, count, crop_path, frame_path, updated_at, watched FROM captures"
        params = ()
        if q:
            sql += " WHERE UPPER(plate) LIKE ? OR UPPER(color) LIKE ?"
            params = (f"%{q}%", f"%{q}%")
        sql += " ORDER BY updated_at DESC"

        with sqlite3.connect(DB_PATH) as con:
            rows = con.execute(sql, params).fetchall()

        self.lbl_hist_total.configure(text=f"{len(rows)} lần bắt được")
        if not rows:
            self.selected_hist_id = None
            self.lbl_preview.configure(image="")
            self.entry_edit_plate.delete(0, "end")
            for v in self.meta_vals.values():
                v.configure(text="---")
            return

        if self.selected_hist_id not in {r[0] for r in rows}:
            self.selected_hist_id = rows[0][0]

        for r in rows:
            rid, plate, color, veh, src, conf, cnt, crop_path, frame_path, ts, watched = r
            active = rid == self.selected_hist_id
            row_f = tk.Frame(
                self.hist_rows_frame,
                bg="#1E293B" if active else "#172033",
                padx=10, pady=8,
                highlightbackground="#EF4444" if watched else ("#3B82F6" if active else "#293548"),
                highlightthickness=2 if watched else 1,
                cursor="hand2",
            )
            row_f.pack(fill="x", pady=4)
            row_f.bind("<Button-1>", lambda _e, x=rid: self._select_history(x))

            p = Path(crop_path) if crop_path else None
            if p and p.exists():
                im = Image.open(p).resize((94, 44))
                tk_im = ImageTk.PhotoImage(im)
                self.thumb_refs.append(tk_im)
                lbl_i = tk.Label(row_f, image=tk_im, bg=row_f["bg"])
                lbl_i.pack(side="left", padx=(0, 10))
                lbl_i.bind("<Button-1>", lambda _e, x=rid: self._select_history(x))

            txt = tk.Frame(row_f, bg=row_f["bg"])
            txt.pack(side="left", fill="both", expand=True)
            title = f"{plate}  ★" if watched else plate
            lbl_p = tk.Label(txt, text=title, bg=row_f["bg"], fg="#FCA5A5" if watched else "#F8FAFC", font=("Segoe UI", 11, "bold"))
            lbl_p.pack(anchor="w")
            lbl_p.bind("<Button-1>", lambda _e, x=rid: self._select_history(x))
            lbl_m = tk.Label(txt, text=f"{color} · {veh} · x{cnt} · {ts}", bg=row_f["bg"], fg="#94A3B8", font=("Segoe UI", 9))
            lbl_m.pack(anchor="w")
            lbl_m.bind("<Button-1>", lambda _e, x=rid: self._select_history(x))

        self._load_preview()

    def _select_history(self, rid: str):
        self.selected_hist_id = rid
        self._render_history()

    def _load_preview(self):
        if not self.selected_hist_id:
            return
        with sqlite3.connect(DB_PATH) as con:
            row = con.execute(
                "SELECT plate, color, vehicle_type, source_type, confidence, count, crop_path, frame_path, updated_at, watched FROM captures WHERE id=?",
                (self.selected_hist_id,),
            ).fetchone()
        if not row:
            return
        plate, color, veh, src, conf, cnt, crop_path, frame_path, ts, watched = row
        self.meta_vals["Biển số"].configure(text=plate)
        self.meta_vals["Thời gian"].configure(text=ts)
        self.meta_vals["Nguồn"].configure(text=src)
        self.meta_vals["Màu biển"].configure(text=color)
        self.meta_vals["Loại xe"].configure(text=veh)
        self.meta_vals["Độ tin cậy"].configure(text=f"{conf}%")
        self.meta_vals["Số lần xác nhận"].configure(text=str(cnt))
        self.entry_edit_plate.delete(0, "end")
        self.entry_edit_plate.insert(0, plate)
        self.btn_watch.configure(text="BỎ THEO DÕI" if watched else "THEO DÕI BIỂN NÀY")

        img_path = frame_path if frame_path and Path(frame_path).exists() else crop_path
        if img_path and Path(img_path).exists():
            im = Image.open(img_path)
            im.thumbnail((360, 175))
            self.preview_tk = ImageTk.PhotoImage(im)
            self.lbl_preview.configure(image=self.preview_tk)

    def _save_plate_edit(self):
        if not self.selected_hist_id:
            return
        raw_val = self.entry_edit_plate.get().strip()
        ok, msg = update_plate_record(self.selected_hist_id, raw_val)
        if not ok:
            messagebox.showwarning("Cảnh báo", msg)
            return
        with sqlite3.connect(DB_PATH) as con:
            row = con.execute("SELECT id FROM captures WHERE plate=?", (msg,)).fetchone()
            if row:
                self.selected_hist_id = row[0]
        self._refresh_all()
        self.lbl_status.configure(text=f"Đã cập nhật biển số thành {msg}.")

    def _open_zoom(self, _e=None):
        if not self.selected_hist_id:
            return
        with sqlite3.connect(DB_PATH) as con:
            row = con.execute("SELECT plate, crop_path, frame_path FROM captures WHERE id=?", (self.selected_hist_id,)).fetchone()
        if not row:
            return
        plate, crop_path, frame_path = row
        img_path = frame_path if frame_path and Path(frame_path).exists() else crop_path
        if not img_path or not Path(img_path).exists():
            return
        top = tk.Toplevel(self.root)
        top.title(f"Ảnh biển {plate}")
        top.configure(bg="#0B1220")
        im = Image.open(img_path)
        im.thumbnail((960, 640))
        tk_im = ImageTk.PhotoImage(im)
        lbl = tk.Label(top, image=tk_im, bg="#0B1220")
        lbl.image = tk_im
        lbl.pack(padx=12, pady=12)

    def _toggle_watch(self):
        if not self.selected_hist_id:
            return
        with sqlite3.connect(DB_PATH) as con:
            row = con.execute("SELECT plate, watched FROM captures WHERE id=?", (self.selected_hist_id,)).fetchone()
            if row:
                plate, w_val = row
                new_val = 0 if w_val else 1
                con.execute("UPDATE captures SET watched=? WHERE id=?", (new_val, self.selected_hist_id))
                con.execute("UPDATE capture_events SET watched=? WHERE plate=?", (new_val, plate))
        self._render_history()

    def _delete_selected(self):
        if not self.selected_hist_id:
            return
        delete_record(self.selected_hist_id)
        self.selected_hist_id = None
        self._refresh_all()

    @staticmethod
    def _safe_plate_filename(plate: str) -> str:
        return re.sub(r"[^A-Za-z0-9_-]+", "_", (plate or "").strip()) or "unknown"

    def _fetch_plate_rows(self, plate: str | None = None):
        with sqlite3.connect(DB_PATH) as con:
            if plate:
                ev_rows = con.execute(
                    """
                    SELECT event_id, plate, color, vehicle_type, source_type, confidence,
                           crop_path, frame_path, captured_at, day_key, watched
                    FROM capture_events
                    WHERE plate=?
                    ORDER BY captured_at DESC
                    """,
                    (plate,),
                ).fetchall()
                if ev_rows:
                    return [
                        (r[0], r[1], r[2], r[3], r[4], r[5], 1, r[6], r[7], r[8], r[9], r[10])
                        for r in ev_rows
                    ]
                return con.execute(
                    """
                    SELECT id, plate, color, vehicle_type, source_type, confidence, count,
                           crop_path, frame_path, updated_at, day_key, watched
                    FROM captures
                    WHERE plate=?
                    ORDER BY updated_at DESC
                    """,
                    (plate,),
                ).fetchall()

            ev_rows = con.execute(
                """
                SELECT event_id, plate, color, vehicle_type, source_type, confidence,
                       crop_path, frame_path, captured_at, day_key, watched
                FROM capture_events
                ORDER BY plate ASC, captured_at DESC
                """
            ).fetchall()
            if ev_rows:
                return [
                    (r[0], r[1], r[2], r[3], r[4], r[5], 1, r[6], r[7], r[8], r[9], r[10])
                    for r in ev_rows
                ]
            return con.execute(
                """
                SELECT id, plate, color, vehicle_type, source_type, confidence, count,
                       crop_path, frame_path, updated_at, day_key, watched
                FROM captures
                ORDER BY plate ASC, updated_at DESC
                """
            ).fetchall()

    def _write_plate_csv(self, out_path: Path, plate: str, rows):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        total_events = len(rows)
        confs = [int(r[5] or 0) for r in rows]
        avg_conf = round(sum(confs) / total_events, 2) if total_events else 0.0
        max_conf = max(confs) if confs else 0
        latest_ts = rows[0][9] if rows else ""
        oldest_ts = rows[-1][9] if rows else ""
        watched_any = any(bool(r[11]) for r in rows)

        headers = [
            "ma_ban_ghi",
            "bien_so",
            "mau_bien",
            "loai_xe",
            "nguon",
            "do_tin_cay_pct",
            "so_lan_xac_nhan",
            "anh_cat_bien",
            "anh_toan_khung",
            "thoi_gian_ghi",
            "ngay",
            "theo_doi",
            "tong_lan_xuat_hien_bien",
            "do_tin_cay_tb_bien",
            "do_tin_cay_cao_nhat_bien",
            "lan_dau_thay",
            "lan_cuoi_thay",
        ]
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for r in rows:
                rid, r_plate, color, vtype, src, conf, cnt, crop_path, frame_path, ts, day_key, watched = r
                writer.writerow([
                    rid,
                    r_plate or plate,
                    color,
                    vtype,
                    src,
                    conf,
                    cnt,
                    crop_path or "",
                    frame_path or "",
                    ts or "",
                    day_key or "",
                    "CO" if (watched or watched_any) else "KHONG",
                    total_events,
                    avg_conf,
                    max_conf,
                    oldest_ts,
                    latest_ts,
                ])

    def _export_csv_each_plate(self):
        rows = self._fetch_plate_rows()
        if not rows:
            self.lbl_status.configure(text="Không có dữ liệu biển số để xuất CSV.")
            return
        grouped: dict[str, list] = {}
        for r in rows:
            grouped.setdefault(r[1] or "UNKNOWN", []).append(r)

        ts = time.strftime("%Y%m%d_%H%M%S")
        out_dir = EXPORTS_DIR / f"csv_tung_bien_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for plate, grp in grouped.items():
            fname = f"bien_so_{self._safe_plate_filename(plate)}.csv"
            self._write_plate_csv(out_dir / fname, plate, grp)
        self.lbl_status.configure(text=f"Đã xuất {len(grouped)} file CSV từng biển tại {out_dir.name}")
        messagebox.showinfo("Xuất CSV từng biển", f"Đã xuất {len(grouped)} file CSV riêng vào:\n{out_dir}")

    def _export_csv_selected_plate(self):
        if not self.selected_hist_id:
            return
        with sqlite3.connect(DB_PATH) as con:
            row = con.execute("SELECT plate FROM captures WHERE id=?", (self.selected_hist_id,)).fetchone()
        if not row:
            return
        plate = row[0]
        rows = self._fetch_plate_rows(plate)
        ts = time.strftime("%Y%m%d_%H%M%S")
        default_name = f"bien_so_{self._safe_plate_filename(plate)}_{ts}.csv"
        p = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialdir=str(EXPORTS_DIR),
            initialfile=default_name,
        )
        if not p:
            return
        self._write_plate_csv(Path(p), plate, rows)
        self.lbl_status.configure(text=f"Đã xuất CSV đầy đủ biển {plate}.")

    def _export_csv_summary(self):
        p = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialdir=str(EXPORTS_DIR),
            initialfile="tong_hop_bien_so.csv",
        )
        if not p:
            return
        with sqlite3.connect(DB_PATH) as con:
            rows = con.execute(
                """
                SELECT id, plate, color, vehicle_type, source_type, confidence, count,
                       crop_path, frame_path, updated_at, day_key, watched
                FROM captures
                ORDER BY updated_at DESC
                """
            ).fetchall()
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([
                "id", "bien_so", "mau_bien", "loai_xe", "nguon", "do_tin_cay_pct",
                "so_lan_xac_nhan", "anh_cat_bien", "anh_toan_khung", "cap_nhat_luc", "ngay", "theo_doi"
            ])
            for r in rows:
                rid, plate, color, vtype, src, conf, cnt, crop_path, frame_path, ts, day_key, watched = r
                w.writerow([
                    rid, plate, color, vtype, src, conf, cnt,
                    crop_path or "", frame_path or "", ts or "", day_key or "",
                    "CO" if watched else "KHONG"
                ])
        self.lbl_status.configure(text=f"Đã xuất CSV tổng hợp: {Path(p).name}")

    def _on_close(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
