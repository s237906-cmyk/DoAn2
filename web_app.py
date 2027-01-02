import base64
import html
import os
import re
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CROPS_DIR = DATA_DIR / "crops"
CROPS_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "history_web.db"

DEMO_MODE = os.getenv("DEMO_MODE", "0") == "1"
DEBUG = os.environ.get("BIENSO_DEBUG", "0") == "1"


def _dbg(*args):
    if DEBUG:
        print("[DBG]", *args)


# ---------------- OCR engines (từ main_gui_6.py + fallback Linux) ----------------
TESS_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
try:
    import config as cfg

    TESS_CMD = getattr(cfg, "TESSERACT_CMD", TESS_CMD)
except Exception:
    pass
TESS_CMD = os.getenv("TESSERACT_CMD") or shutil.which("tesseract") or TESS_CMD

pytesseract = None
try:
    import pytesseract as _tess

    if Path(TESS_CMD).exists() or shutil.which(TESS_CMD):
        _tess.pytesseract.tesseract_cmd = str(TESS_CMD)
    pytesseract = _tess
except Exception:
    pytesseract = None

rapid_ocr = None
try:
    from rapidocr_onnxruntime import RapidOCR

    rapid_ocr = RapidOCR()
except Exception as e:
    print("[WARN] RapidOCR not available:", e)
    rapid_ocr = None


# ---------------- YOLO models ----------------
def _load_yolo(label, paths):
    if DEMO_MODE:
        return None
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
PROV_FIX = {"O": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5"}
TAIL_FIX = {"O": "0", "Q": "0", "D": "0", "C": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id TEXT PRIMARY KEY,
                plate TEXT,
                vehicle_type TEXT,
                confidence REAL,
                latency_ms INTEGER,
                crop_name TEXT,
                created_at TEXT
            )
            """
        )


def clean_alnum(raw: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (raw or "").upper())


def is_ad_text(raw: str) -> bool:
    s = clean_alnum(raw)
    if not s:
        return True
    return any(k in s for k in AD_KEYWORDS)


def _is_full_plate(plate: str) -> bool:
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
    top = clean_alnum(top_raw)
    if not (3 <= len(top) <= 5) or is_ad_text(top):
        return ""
    prov = _fix_prov(top[:2])
    if prov is None:
        return ""
    rest = top[2:]
    if len(rest) == 2 and rest[1] in "IL":
        rest = rest[0] + "1"
    m = re.fullmatch(r"([A-Z]{1,2})([1-9]?)", rest)
    if not m:
        return ""
    if len(m.group(1)) == 1 and not m.group(2):
        return ""
    tail = _fix_tail(clean_alnum(bottom_raw))
    if not tail or len(tail) != 5:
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


def trim_border(crop: np.ndarray, ratio_x: float = 0.04, ratio_y: float = 0.03) -> np.ndarray:
    h, w = crop.shape[:2]
    px, py = int(w * ratio_x), int(h * ratio_y)
    if w - 2 * px < 20 or h - 2 * py < 12:
        return crop
    return crop[py : h - py, px : w - px]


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


def _ocr_line_tess(crop: np.ndarray):
    if pytesseract is None or crop.size == 0:
        return "", 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, w = gray.shape[:2]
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
    items = _rapid_items(img)
    if items:
        return [(_row_variants(row), sum(i["s"] for i in row) / len(row)) for row in _group_rows(items)]
    txt, sc = _ocr_line_tess(img)
    return [([txt], sc)] if txt else []


def _pad_plate(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, img.shape[2])
    color = tuple(int(c) for c in np.median(border, axis=0))
    p = max(10, int(0.12 * min(h, w)))
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=color)


def _dot_alternatives(plate: str):
    m = re.fullmatch(r"(\d{2})([A-Z])([COQ])-(\d{3}\.\d{2})", plate)
    return f"{m.group(1)}{m.group(2)}-{m.group(4)}" if m else None


def ocr_plate_flexible(crop: np.ndarray):
    if crop is None or crop.size == 0:
        return "", 0.0, False, ""
    h, w = crop.shape[:2]
    if w < 36 or h < 18:
        return "", 0.0, False, ""

    ratio_y = 0.12 if (w / max(h, 1)) > 2.8 else 0.03
    inner = trim_border(crop, ratio_x=0.04, ratio_y=ratio_y)
    ih, iw = inner.shape[:2]
    aspect = iw / max(ih, 1)

    padded = _pad_plate(inner)
    gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
    up = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(up)
    passes = [
        (_read_lines(padded), 1.00),
        (_read_lines(inner), 0.92),
        (_read_lines(cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)), 0.85),
    ]

    cands = []
    for pi, (lines, mult) in enumerate(passes):
        for variants, sc in lines:
            for v in variants:
                plate = normalize_and_clamp_vn_plate(v)
                if plate:
                    options = [(plate, 0.9)]
                    alt = _dot_alternatives(plate)
                    if alt:
                        options = [(alt, 1.0), (plate, 0.9)]
                    for p, wgt in options:
                        prio = 2 if _is_full_plate(p) else 1
                        cands.append(((prio, len(re.sub(r"\D", "", p)), sc * mult * wgt), p, "1 dòng", pi))
        if 0.8 <= aspect <= 2.3:
            for (v1, s1), (v2, s2) in zip(lines, lines[1:]):
                for t1 in v1[:2]:
                    for t2 in v2[:2]:
                        plate = two_line_plate(t1, t2)
                        if plate:
                            cands.append(((3, len(re.sub(r"\D", "", plate)), (s1 + s2) / 2 * mult), plate, "2 dòng", pi))

    if not cands:
        _dbg("không đọc được biển;", [v for vs, _ in passes[0][0] for v in vs])
        return "", 0.0, False, ""

    votes = {}
    for _, plate, _, pi in cands:
        votes.setdefault(plate, set()).add(pi)
    cands.sort(key=lambda c: (c[0][0], c[0][1], len(votes[c[1]]), c[0][2]), reverse=True)
    best_key, best_plate, layout, _ = cands[0]
    conf = float(min(99, max(50, best_key[2] * 100)))
    if not _is_full_plate(best_plate):
        conf = min(conf, 70.0)
    return best_plate, round(conf, 1), True, layout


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


def _expand_box(box, w: int, h: int, px: float = 0.22, py: float = 0.28):
    x1, y1, x2, y2 = box
    dx, dy = int((x2 - x1) * px), int((y2 - y1) * py)
    return (max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy))


def detect_and_read(frame: np.ndarray):
    t0 = time.perf_counter()
    h, w = frame.shape[:2]
    frame_area = max(1, h * w)
    vehicle_type = "Phương tiện"
    veh_boxes = []

    if veh_model is not None:
        try:
            res_v = veh_model.predict(frame, verbose=False, classes=[2, 3, 5, 7], conf=0.28)[0]
            if len(res_v.boxes) > 0:
                for b, c in zip(res_v.boxes.xyxy.cpu().numpy(), res_v.boxes.cls.cpu().numpy()):
                    vx1, vy1, vx2, vy2 = map(int, b[:4])
                    veh_boxes.append((vx1, vy1, vx2, vy2, VEH_MAP.get(int(c), "Phương tiện")))
                vehicle_type = veh_boxes[0][4]
        except Exception as e:
            print("[WARN] veh_model predict error:", e)

    boxes = []
    if plate_model is not None:
        try:
            res_p = plate_model.predict(frame, verbose=False, conf=0.30)[0]
            for i, b in enumerate(res_p.boxes.xyxy.cpu().numpy()):
                x1, y1, x2, y2 = map(int, b[:4])
                if x2 - x1 < 28 or y2 - y1 < 16:
                    continue
                px, py = int((x2 - x1) * 0.18), int((y2 - y1) * 0.22)
                box = (max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py))
                if ((box[2] - box[0]) * (box[3] - box[1])) < frame_area * 0.55:
                    det_conf = float(res_p.boxes.conf[i].item()) if len(res_p.boxes.conf) > i else 0.5
                    boxes.append((box, det_conf))
        except Exception as e:
            print("[WARN] plate_model predict error:", e)

    if not boxes and veh_boxes:
        for vx1, vy1, vx2, vy2, _ in veh_boxes[:6]:
            sub = (vx1, vy1 + int((vy2 - vy1) * 0.35), vx2, vy2)
            if sub[3] > sub[1] + 24:
                boxes.append((sub, 0.35))
    if not boxes:
        boxes.append(((0, 0, w, h), 0.2))

    annotated = frame.copy()
    best = None
    for box, det_conf in boxes[:12]:
        chosen = None
        for b in dict.fromkeys([box, _expand_box(box, w, h)]):
            x1, y1, x2, y2 = b
            plate, conf, ok, layout = ocr_plate_flexible(frame[y1:y2, x1:x2])
            if ok and conf >= 58:
                chosen = (plate, conf, b, layout)
                if _is_full_plate(plate) and conf >= 80:
                    break
        x1, y1, x2, y2 = chosen[2] if chosen else box
        plate = chosen[0] if chosen else ""
        color = (16, 185, 129) if plate else (30, 64, 175)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        if plate:
            crop = frame[y1:y2, x1:x2].copy()
            vtype = vehicle_type
            for vx1, vy1, vx2, vy2, vt in veh_boxes:
                if vx1 <= (x1 + x2) / 2 <= vx2 and vy1 <= (y1 + y2) / 2 <= vy2:
                    vtype = vt
                    break
            if vtype == "Phương tiện" and chosen[3] == "2 dòng":
                vtype = "Xe máy"
            score = round(chosen[1] * 0.7 + det_conf * 30, 1)
            if best is None or score > best["confidence"]:
                best = {
                    "plate": plate,
                    "confidence": min(score, 99.8),
                    "color": detect_color(crop),
                    "vehicle_type": vtype,
                    "crop": crop,
                    "box": [x1, y1, x2, y2],
                }

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return annotated, best, vehicle_type, latency_ms


def save_history(plate: str, vehicle_type: str, confidence: float, latency_ms: int, crop: np.ndarray) -> dict:
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    item_id = uuid.uuid4().hex[:10]
    crop_name = f"{item_id}.jpg"
    cv2.imwrite(str(CROPS_DIR / crop_name), crop)
    created_at = time.strftime("%H:%M:%S")
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO history VALUES (?,?,?,?,?,?,?)",
            (item_id, plate, vehicle_type, confidence, latency_ms, crop_name, created_at),
        )
    return {
        "id": item_id,
        "plate": html.escape(plate),
        "vehicle_type": html.escape(vehicle_type),
        "confidence": confidence,
        "latency_ms": latency_ms,
        "crop_url": f"/crops/{crop_name}",
        "created_at": created_at,
    }


app = FastAPI(title="VN LPR AI")
init_db()
app.mount("/crops", StaticFiles(directory=str(CROPS_DIR)), name="crops")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "demo_mode": DEMO_MODE,
        "rapid_ocr": rapid_ocr is not None,
        "tesseract": pytesseract is not None,
        "plate_model": plate_model is not None,
        "veh_model": veh_model is not None,
    }


@app.get("/api/history")
def get_history():
    with sqlite3.connect(DB_PATH) as con:
        rows = con.execute(
            "SELECT id, plate, vehicle_type, confidence, latency_ms, crop_name, created_at FROM history ORDER BY rowid DESC LIMIT 5"
        ).fetchall()
    return [
        {
            "id": r[0], "plate": r[1], "vehicle_type": r[2], "confidence": r[3],
            "latency_ms": r[4], "crop_url": f"/crops/{r[5]}", "created_at": r[6],
        }
        for r in rows
    ]


@app.delete("/api/history/{item_id}")
def delete_history(item_id: str):
    with sqlite3.connect(DB_PATH) as con:
        row = con.execute("SELECT crop_name FROM history WHERE id=?", (item_id,)).fetchone()
        con.execute("DELETE FROM history WHERE id=?", (item_id,))
    if row and row[0]:
        p = CROPS_DIR / Path(row[0]).name
        if p.exists():
            p.unlink()
    return {"ok": True}


@app.post("/api/recognize")
async def recognize_image(file: UploadFile = File(...)):
    raw = await file.read()
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"error": "Ảnh không hợp lệ"}, status_code=400)
    annotated, best, veh_type, latency_ms = detect_and_read(frame)
    _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    final_veh = best["vehicle_type"] if best else veh_type
    record = save_history(best["plate"], final_veh, best["confidence"], latency_ms, best["crop"]) if best else None
    return {
        "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
        "plate": best["plate"] if best else None,
        "confidence": best["confidence"] if best else 0,
        "color": best["color"] if best else None,
        "vehicle_type": final_veh,
        "latency_ms": latency_ms,
        "record": record,
    }


@app.websocket("/ws/stream")
async def stream_ws(ws: WebSocket):
    await ws.accept()
    busy = False
    last_plate = ""
    last_emit = 0.0
    try:
        while True:
            data = await ws.receive_bytes()
            if busy:
                continue
            busy = True
            try:
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                annotated, best, veh_type, latency_ms = detect_and_read(frame)
                _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                final_veh = best["vehicle_type"] if best else veh_type
                payload = {
                    "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
                    "vehicle_type": final_veh,
                    "latency_ms": latency_ms,
                    "matched": None,
                }
                now = time.time()
                if best and (best["plate"] != last_plate or now - last_emit > 2.5):
                    last_plate = best["plate"]
                    last_emit = now
                    payload["matched"] = save_history(best["plate"], final_veh, best["confidence"], latency_ms, best["crop"])
                await ws.send_json(payload)
            finally:
                busy = False
    except WebSocketDisconnect:
        pass


HTML_PAGE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>VN LPR AI</title>
<style>
  :root{--bg:#F8FAFC;--card:#fff;--primary:#1E40AF;--ok:#10B981;--text:#0F172A;--muted:#64748B;--line:#E2E8F0}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,sans-serif}
  header{background:var(--card);border-bottom:1px solid var(--line);padding:14px 20px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
  .brand{font-weight:700;font-size:18px;color:var(--primary)}
  .mode-group{display:flex;gap:8px}
  .wrap{max-width:1280px;margin:20px auto;padding:0 16px;display:grid;grid-template-columns:1.5fr 1fr;gap:20px}
  @media (max-width:900px){.wrap{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px}
  .drop{border:2px dashed #CBD5E1;border-radius:12px;min-height:360px;display:flex;align-items:center;justify-content:center;position:relative;overflow:hidden;background:#F1F5F9}
  .drop.active{border-color:var(--primary)}
  .drop img,.drop video{width:100%;max-height:480px;object-fit:contain;display:block}
  .loading{position:absolute;inset:0;background:rgba(15,23,42,.45);color:#fff;display:none;align-items:center;justify-content:center;font-weight:600;font-size:16px}
  .loading.show{display:flex}
  .actions{display:flex;gap:12px;margin-top:14px;flex-wrap:wrap}
  button{border:0;border-radius:10px;padding:14px 20px;font-size:16px;font-weight:600;cursor:pointer}
  button:disabled{opacity:.45;cursor:not-allowed}
  .btn-primary{background:var(--primary);color:#fff;flex:1;min-width:170px}
  .btn-ok{background:var(--ok);color:#fff;min-width:140px}
  .btn-ghost{background:#E2E8F0;color:var(--text)}
  .btn-del{background:#FEE2E2;color:#B91C1C;padding:8px 12px;font-size:13px;border-radius:8px}
  .hero{border:1px solid var(--line);border-left:5px solid var(--ok);border-radius:12px;padding:16px;background:#F8FAFC}
  .plate{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:34px;font-weight:800;letter-spacing:2px;color:var(--primary)}
  .meta{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px;font-size:14px;color:var(--muted)}
  .meta strong{display:block;color:var(--text);font-size:16px}
  table{width:100%;border-collapse:collapse;margin-top:12px}
  th,td{padding:8px 6px;border-bottom:1px solid var(--line);text-align:left;font-size:13px;vertical-align:middle}
  .thumb{width:76px;height:36px;object-fit:cover;border-radius:6px;border:1px solid var(--line)}
  .mono{font-family:ui-monospace,monospace;font-weight:700}
</style>
</head>
<body>
<header>
  <div class="brand">VN LPR AI</div>
  <div class="mode-group">
    <button id="modeImg" class="btn-primary" onclick="setMode('image')">Tải ảnh lên</button>
    <button id="modeCam" class="btn-ghost" onclick="setMode('cam')">Camera trực tiếp</button>
  </div>
</header>
<main class="wrap">
  <section class="card">
    <div id="drop" class="drop" ondragover="event.preventDefault();drop.classList.add('active')" ondragleave="drop.classList.remove('active')" ondrop="onDrop(event)">
      <span id="placeholder" style="color:#64748B;padding:20px;text-align:center">Kéo-thả ảnh JPG/PNG vào đây hoặc bấm "Tải ảnh khác"</span>
      <img id="preview" style="display:none" />
      <video id="video" autoplay playsinline muted style="display:none"></video>
      <div id="loading" class="loading">AI đang quét...</div>
    </div>
    <input id="fileInput" type="file" accept="image/jpeg,image/png" hidden onchange="onFile(this.files[0])" />
    <div class="actions" id="imgActions">
      <button id="btnRun" class="btn-primary" onclick="runImage()" disabled>Nhận diện ngay</button>
      <button class="btn-ghost" onclick="fileInput.click()">Tải ảnh khác</button>
    </div>
    <div class="actions" id="camActions" style="display:none">
      <button id="btnStart" class="btn-ok" onclick="startCam()">Bắt đầu</button>
      <button id="btnStop" class="btn-ghost" onclick="stopCam()" disabled>Dừng</button>
    </div>
  </section>
  <section class="card">
    <div class="hero">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
        <div id="plateText" class="plate">---</div>
        <button class="btn-ghost" style="padding:10px 14px;font-size:14px" onclick="copyPlate()">Copy</button>
      </div>
      <div class="meta">
        <div>Độ chính xác<strong id="confText">0%</strong></div>
        <div>Thời gian<strong id="msText">0 ms</strong></div>
        <div>Loại xe<strong id="vehText">---</strong></div>
      </div>
    </div>
    <h3 style="margin:18px 0 6px;font-size:15px">5 lượt nhận diện gần nhất</h3>
    <table>
      <thead><tr><th>Biển</th><th>Số xe</th><th>Loại</th><th>%</th><th></th></tr></thead>
      <tbody id="histBody"></tbody>
    </table>
  </section>
</main>
<script>
let mode='image',currentFile=null,stream=null,ws=null,timer=null;
const drop=document.getElementById('drop'),preview=document.getElementById('preview'),video=document.getElementById('video'),loading=document.getElementById('loading');
function esc(v){return String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function setMode(m){mode=m;stopCam();const isImg=m==='image';modeImg.className=isImg?'btn-primary':'btn-ghost';modeCam.className=isImg?'btn-ghost':'btn-primary';imgActions.style.display=isImg?'flex':'none';camActions.style.display=isImg?'none':'flex';video.style.display='none';preview.style.display=currentFile&&isImg?'block':'none';placeholder.style.display=(!currentFile&&isImg)?'block':'none';}
function onDrop(e){e.preventDefault();drop.classList.remove('active');if(e.dataTransfer.files[0])onFile(e.dataTransfer.files[0]);}
function onFile(f){if(!f)return;currentFile=f;preview.src=URL.createObjectURL(f);preview.style.display='block';placeholder.style.display='none';btnRun.disabled=false;}
async function runImage(){if(!currentFile)return;loading.classList.add('show');btnRun.disabled=true;const fd=new FormData();fd.append('file',currentFile);const res=await fetch('/api/recognize',{method:'POST',body:fd}).then(r=>r.json());loading.classList.remove('show');btnRun.disabled=false;if(res.image)preview.src=res.image;renderResult(res.plate||'KHÔNG RÕ',res.confidence,res.latency_ms,res.vehicle_type);loadHistory();}
async function startCam(){btnStart.disabled=true;btnStop.disabled=false;stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:960,height:540},audio:false});video.srcObject=stream;video.style.display='block';preview.style.display='none';placeholder.style.display='none';const proto=location.protocol==='https:'?'wss':'ws';ws=new WebSocket(`${proto}://${location.host}/ws/stream`);ws.onmessage=ev=>{const d=JSON.parse(ev.data);renderResult(d.matched?d.matched.plate:plateText.textContent,d.matched?d.matched.confidence:confText.textContent.replace('%',''),d.latency_ms,d.vehicle_type);if(d.matched)loadHistory();};const canvas=document.createElement('canvas');timer=setInterval(()=>{if(!ws||ws.readyState!==1||video.readyState<2)return;canvas.width=640;canvas.height=360;canvas.getContext('2d').drawImage(video,0,0,640,360);canvas.toBlob(b=>b&&ws.send(b),'image/jpeg',0.65);},120);}
function stopCam(){clearInterval(timer);timer=null;if(ws){ws.close();ws=null;}if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}btnStart.disabled=false;btnStop.disabled=true;}
function renderResult(plate,conf,ms,veh){plateText.textContent=plate||'---';confText.textContent=`${Number(conf||0).toFixed(1)}%`;msText.textContent=`${ms||0} ms`;vehText.textContent=veh||'---';}
function copyPlate(){navigator.clipboard?.writeText(plateText.textContent);}
async function loadHistory(){const rows=await fetch('/api/history').then(r=>r.json());histBody.innerHTML=rows.map(r=>`<tr><td><img class="thumb" src="${esc(r.crop_url)}" alt="biển" /></td><td class="mono">${esc(r.plate)}</td><td>${esc(r.vehicle_type)}</td><td>${Number(r.confidence).toFixed(1)}%</td><td><button class="btn-del" onclick="delItem('${esc(r.id)}')">Xóa</button></td></tr>`).join('');}
async function delItem(id){await fetch(`/api/history/${encodeURIComponent(id)}`,{method:'DELETE'});loadHistory();}
loadHistory();
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return HTMLResponse(HTML_PAGE)
