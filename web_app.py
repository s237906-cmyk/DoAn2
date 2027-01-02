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

# ---------------- OCR engines (RapidOCR -> Tesseract fallback) ----------------
rapid_ocr = None
try:
    from rapidocr_onnxruntime import RapidOCR

    rapid_ocr = RapidOCR()
except Exception:
    rapid_ocr = None

pytesseract = None
try:
    import pytesseract as _tess

    cmd = (
        os.getenv("TESSERACT_CMD")
        or shutil.which("tesseract")
        or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    if Path(cmd).exists() or shutil.which(cmd):
        _tess.pytesseract.tesseract_cmd = cmd
    pytesseract = _tess
except Exception:
    pytesseract = None

# ---------------- YOLO models ----------------
veh_model = None
plate_model = None
if not DEMO_MODE:
    try:
        from ultralytics import YOLO

        veh_weight = BASE_DIR / "yolov8n.pt"
        veh_model = YOLO(str(veh_weight) if veh_weight.exists() else "yolov8n.pt")
        p_path = BASE_DIR / "models" / "plate_best.pt"
        if p_path.exists():
            plate_model = YOLO(str(p_path))
    except Exception:
        veh_model = None
        plate_model = None

VN_PLATE_RE = re.compile(r"^(?:\d{2}[A-Z]{1,2}\d{4,5}|\d{2}[A-Z]\d{3}\.\d{2})$")
PROV_FIX = {"O": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5"}
TAIL_FIX = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "C": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
}
AD_KEYWORDS = (
    "EPGO",
    "BIENSO",
    "XEMAY",
    "NGUYENDECAL",
    "ZALO",
    "FACEBOOK",
    "HTTP",
    "WWW",
    "COM",
    "HOTLINE",
)
VEH_NAMES = {2: "Ô tô", 3: "Xe máy", 5: "Xe khách", 7: "Xe tải"}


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
    return (not s) or any(k in s for k in AD_KEYWORDS)


def normalize_plate(raw: str) -> str:
    s = clean_alnum(raw)
    if len(s) < 6 or is_ad_text(s):
        return ""
    prov = "".join(PROV_FIX.get(c, c) for c in s[:2])
    if not (prov.isdigit() and 10 <= int(prov) <= 99):
        return ""
    rest = s[2:]
    m = re.fullmatch(r"([A-Z]{1,2}[0-9]?)([A-Z0-9]{4,5})", rest)
    if not m:
        return ""
    series, tail_raw = m.groups()
    tail = "".join(TAIL_FIX.get(c, c) for c in tail_raw)
    if not tail.isdigit():
        return ""
    cand = f"{prov}{series}{tail}"
    return cand if VN_PLATE_RE.match(cand) else ""


def _pad_plate(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, img.shape[2])
    color = tuple(int(c) for c in np.median(border, axis=0))
    p = max(8, int(0.12 * min(h, w)))
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=color)


def _rapid_lines(img: np.ndarray) -> list[tuple[str, float]]:
    if rapid_ocr is None or img is None or img.size == 0:
        return []
    try:
        res, _ = rapid_ocr(img)
    except Exception:
        return []
    if not res:
        return []
    items = []
    for it in res:
        score = float(it[2]) if len(it) > 2 else 0.7
        txt = clean_alnum(it[1])
        if score < 0.5 or not txt or is_ad_text(txt):
            continue
        ys = [p[1] for p in it[0]]
        xs = [p[0] for p in it[0]]
        items.append((sum(ys) / 2.0, min(xs), txt, score))
    if not items:
        return []
    items.sort(key=lambda x: (x[0], x[1]))
    rows = []
    for cy, cx, txt, sc in items:
        if rows and abs(cy - rows[-1][0]) < 18:
            rows[-1][1].append((cx, txt, sc))
        else:
            rows.append([cy, [(cx, txt, sc)]])
    out = []
    for _, grp in rows:
        grp.sort(key=lambda x: x[0])
        out.append(("".join(x[1] for x in grp), sum(x[2] for x in grp) / len(grp) * 100.0))
    return out


def _tess_text(img: np.ndarray, psm: int = 7) -> tuple[str, float]:
    if pytesseract is None or img is None or img.size == 0:
        return "", 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.resize(gray, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC)
    try:
        data = pytesseract.image_to_data(
            gray,
            config=f"--psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-",
            output_type=pytesseract.Output.DICT,
        )
        words = [
            w for w, c in zip(data["text"], data["conf"])
            if str(c) not in ("-1", "") and w.strip()
        ]
        confs = [float(c) for c in data["conf"] if str(c) not in ("-1", "")]
        if not words:
            return "", 0.0
        return "".join(words), round(sum(confs) / max(len(confs), 1), 1)
    except Exception:
        return "", 0.0


def ocr_plate(crop: np.ndarray) -> tuple[str, float]:
    if crop is None or crop.size == 0:
        return "", 0.0

    variants = [crop, _pad_plate(crop)]
    for im in variants:
        lines = _rapid_lines(im)
        if lines:
            merged = "".join(t for t, _ in lines)
            p = normalize_plate(merged)
            if p:
                return p, round(min(99.5, sum(s for _, s in lines) / len(lines)), 1)
            for t, s in lines:
                p = normalize_plate(t)
                if p:
                    return p, round(min(99.5, s), 1)

        for psm in (7, 6):
            txt, conf = _tess_text(im, psm=psm)
            p = normalize_plate(txt)
            if p:
                return p, min(99.5, conf)

    # Fallback biển 2 dòng: cắt nửa trên + nửa dưới
    h, w = crop.shape[:2]
    if h >= 24 and w >= 24:
        top = crop[: int(h * 0.52), :]
        bot = crop[int(h * 0.45) :, :]
        t1, c1 = ocr_plate_line_only(top)
        t2, c2 = ocr_plate_line_only(bot)
        merged = normalize_plate(t1 + t2)
        if merged:
            conf = round((c1 + c2) / 2.0, 1) if (c1 or c2) else 70.0
            return merged, min(conf, 99.0)

    return "", 0.0


def ocr_plate_line_only(crop: np.ndarray) -> tuple[str, float]:
    if crop is None or crop.size == 0:
        return "", 0.0
    lines = _rapid_lines(_pad_plate(crop))
    if lines:
        return "".join(t for t, _ in lines), round(min(99.5, sum(s for _, s in lines) / len(lines)), 1)
    return _tess_text(_pad_plate(crop), psm=7)


def detect_and_read(frame: np.ndarray):
    t0 = time.perf_counter()
    h, w = frame.shape[:2]
    boxes = []
    vehicle_type = "Phương tiện"

    if plate_model is not None:
        res = plate_model.predict(frame, verbose=False, conf=0.30)[0]
        for i, b in enumerate(res.boxes.xyxy.cpu().numpy()):
            x1, y1, x2, y2 = map(int, b[:4])
            conf = float(res.boxes.conf[i].item()) if len(res.boxes.conf) > i else 0.5
            px, py = int((x2 - x1) * 0.15), int((y2 - y1) * 0.20)
            x1, y1 = max(0, x1 - px), max(0, y1 - py)
            x2, y2 = min(w, x2 + px), min(h, y2 + py)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2, conf))

    if veh_model is not None:
        res_v = veh_model.predict(frame, verbose=False, classes=[2, 3, 5, 7], conf=0.30)[0]
        if len(res_v.boxes) > 0:
            cls_id = int(res_v.boxes.cls[0].item())
            vehicle_type = VEH_NAMES.get(cls_id, "Phương tiện")
        if not boxes:
            for b, c in zip(res_v.boxes.xyxy.cpu().numpy(), res_v.boxes.conf.cpu().numpy()):
                vx1, vy1, vx2, vy2 = map(int, b[:4])
                py1 = vy1 + int((vy2 - vy1) * 0.35)
                vx1, py1 = max(0, vx1), max(0, py1)
                vx2, vy2 = min(w, vx2), min(h, vy2)
                if vx2 > vx1 and vy2 > py1:
                    boxes.append((vx1, py1, vx2, vy2, float(c)))

    if not boxes:
        boxes.append((0, 0, w, h, 0.2))

    best = None
    annotated = frame.copy()
    for x1, y1, x2, y2, det_conf in boxes[:5]:
        crop = frame[y1:y2, x1:x2]
        plate, ocr_conf = ocr_plate(crop)
        color = (16, 185, 129) if plate else (30, 64, 175)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        if plate:
            score = round(ocr_conf * 0.7 + det_conf * 30, 1)
            if best is None or score > best["confidence"]:
                best = {
                    "plate": plate,
                    "confidence": min(score, 99.8),
                    "crop": crop,
                    "box": [x1, y1, x2, y2],
                }

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return annotated, best, vehicle_type, latency_ms


def save_history(
    plate: str, vehicle_type: str, confidence: float, latency_ms: int, crop: np.ndarray
) -> dict:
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
            """
            SELECT id, plate, vehicle_type, confidence, latency_ms, crop_name, created_at
            FROM history ORDER BY rowid DESC LIMIT 5
            """
        ).fetchall()
    return [
        {
            "id": r[0],
            "plate": r[1],
            "vehicle_type": r[2],
            "confidence": r[3],
            "latency_ms": r[4],
            "crop_url": f"/crops/{r[5]}",
            "created_at": r[6],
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
    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"error": "Ảnh không hợp lệ"}, status_code=400)
    annotated, best, veh_type, latency_ms = detect_and_read(frame)
    _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    img_b64 = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
    record = None
    if best:
        record = save_history(
            best["plate"], veh_type, best["confidence"], latency_ms, best["crop"]
        )
    return {
        "image": img_b64,
        "plate": best["plate"] if best else None,
        "confidence": best["confidence"] if best else 0,
        "vehicle_type": veh_type,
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
                arr = np.frombuffer(data, np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                annotated, best, veh_type, latency_ms = detect_and_read(frame)
                _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                payload = {
                    "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
                    "vehicle_type": veh_type,
                    "latency_ms": latency_ms,
                    "matched": None,
                }
                now = time.time()
                if best and (best["plate"] != last_plate or now - last_emit > 2.5):
                    last_plate = best["plate"]
                    last_emit = now
                    rec = save_history(
                        best["plate"], veh_type, best["confidence"], latency_ms, best["crop"]
                    )
                    payload["matched"] = rec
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
let mode = 'image', currentFile = null, stream = null, ws = null, timer = null;
const drop = document.getElementById('drop'), preview = document.getElementById('preview'), video = document.getElementById('video'), loading = document.getElementById('loading');

function esc(v){ return String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

function setMode(m){
  mode = m; stopCam();
  const isImg = m === 'image';
  modeImg.className = isImg ? 'btn-primary' : 'btn-ghost';
  modeCam.className = isImg ? 'btn-ghost' : 'btn-primary';
  imgActions.style.display = isImg ? 'flex' : 'none';
  camActions.style.display = isImg ? 'none' : 'flex';
  video.style.display = 'none';
  preview.style.display = currentFile && isImg ? 'block' : 'none';
  placeholder.style.display = (!currentFile && isImg) ? 'block' : 'none';
}

function onDrop(e){ e.preventDefault(); drop.classList.remove('active'); if(e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]); }
function onFile(f){ if(!f) return; currentFile = f; preview.src = URL.createObjectURL(f); preview.style.display='block'; placeholder.style.display='none'; btnRun.disabled = false; }

async function runImage(){
  if(!currentFile) return;
  loading.classList.add('show'); btnRun.disabled = true;
  const fd = new FormData(); fd.append('file', currentFile);
  const res = await fetch('/api/recognize', {method:'POST', body:fd}).then(r=>r.json());
  loading.classList.remove('show'); btnRun.disabled = false;
  if(res.image) preview.src = res.image;
  renderResult(res.plate || 'KHÔNG RÕ', res.confidence, res.latency_ms, res.vehicle_type);
  loadHistory();
}

async function startCam(){
  btnStart.disabled = true; btnStop.disabled = false;
  stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:960,height:540}, audio:false});
  video.srcObject = stream; video.style.display = 'block'; preview.style.display = 'none'; placeholder.style.display = 'none';
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
  ws.onmessage = (ev)=>{
    const d = JSON.parse(ev.data);
    renderResult(d.matched ? d.matched.plate : plateText.textContent, d.matched ? d.matched.confidence : confText.textContent.replace('%',''), d.latency_ms, d.vehicle_type);
    if(d.matched) loadHistory();
  };
  const canvas = document.createElement('canvas');
  timer = setInterval(()=>{
    if(!ws || ws.readyState !== 1 || video.readyState < 2) return;
    canvas.width = 640; canvas.height = 360;
    canvas.getContext('2d').drawImage(video, 0, 0, 640, 360);
    canvas.toBlob(b => b && ws.send(b), 'image/jpeg', 0.65);
  }, 120);
}

function stopCam(){
  clearInterval(timer); timer = null;
  if(ws){ ws.close(); ws = null; }
  if(stream){ stream.getTracks().forEach(t=>t.stop()); stream = null; }
  btnStart.disabled = false; btnStop.disabled = true;
}

function renderResult(plate, conf, ms, veh){
  plateText.textContent = plate || '---';
  confText.textContent = `${Number(conf||0).toFixed(1)}%`;
  msText.textContent = `${ms||0} ms`;
  vehText.textContent = veh || '---';
}

function copyPlate(){ navigator.clipboard?.writeText(plateText.textContent); }

async function loadHistory(){
  const rows = await fetch('/api/history').then(r=>r.json());
  histBody.innerHTML = rows.map(r=>`
    <tr>
      <td><img class="thumb" src="${esc(r.crop_url)}" alt="biển" /></td>
      <td class="mono">${esc(r.plate)}</td>
      <td>${esc(r.vehicle_type)}</td>
      <td>${Number(r.confidence).toFixed(1)}%</td>
      <td><button class="btn-del" onclick="delItem('${esc(r.id)}')">Xóa</button></td>
    </tr>
  `).join('');
}

async function delItem(id){ await fetch(`/api/history/${encodeURIComponent(id)}`, {method:'DELETE'}); loadHistory(); }
loadHistory();
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return HTMLResponse(HTML_PAGE)
