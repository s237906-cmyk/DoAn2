import csv
import sqlite3
import time
from pathlib import Path
import cv2
import numpy as np


class PlateDatabase:
    def __init__(self, db_path: Path, crops_dir: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir = crops_dir
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS license_plates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate TEXT NOT NULL,
                color TEXT NOT NULL DEFAULT 'Trắng',
                vehicle_type TEXT NOT NULL DEFAULT 'Không rõ',
                confidence REAL NOT NULL DEFAULT 0.0,
                votes INTEGER NOT NULL DEFAULT 1,
                watched INTEGER NOT NULL DEFAULT 0,
                crop_path TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.conn.commit()

    def record_plate(
        self,
        plate: str,
        color: str,
        vehicle_type: str,
        confidence: float,
        crop_bgr: np.ndarray | None = None,
    ) -> tuple[bool, int]:
        crop_file = ""
        if crop_bgr is not None and crop_bgr.size > 0:
            safe_name = "".join(ch for ch in plate if ch.isalnum() or ch in "-_")
            fname = f"{safe_name}_{int(time.time() * 1000)}.jpg"
            full = self.crops_dir / fname
            cv2.imwrite(str(full), crop_bgr)
            crop_file = str(full)

        row = self.conn.execute(
            "SELECT id, votes, watched FROM license_plates WHERE plate = ? ORDER BY id DESC LIMIT 1",
            (plate,),
        ).fetchone()

        if row:
            rec_id, votes, watched = row
            self.conn.execute(
                """
                UPDATE license_plates
                SET votes = ?, color = ?, vehicle_type = ?,
                    confidence = MAX(confidence, ?),
                    crop_path = CASE WHEN ? != '' THEN ? ELSE crop_path END,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (votes + 1, color, vehicle_type, confidence, crop_file, crop_file, rec_id),
            )
            self.conn.commit()
            return bool(watched), votes + 1

        self.conn.execute(
            """
            INSERT INTO license_plates (plate, color, vehicle_type, confidence, votes, watched, crop_path)
            VALUES (?, ?, ?, ?, 1, 0, ?)
            """,
            (plate, color, vehicle_type, confidence, crop_file),
        )
        self.conn.commit()
        return False, 1

    def set_watched(self, plate: str, watched: int) -> None:
        self.conn.execute("UPDATE license_plates SET watched = ? WHERE plate = ?", (watched, plate))
        self.conn.commit()

    def fetch_history(self, keyword: str = "", color_filter: str = "Tất cả"):
        sql = "SELECT id, plate, color, vehicle_type, confidence, votes, watched, updated_at, crop_path FROM license_plates WHERE 1=1"
        params = []
        if keyword.strip():
            sql += " AND plate LIKE ?"
            params.append(f"%{keyword.strip().upper()}%")
        if color_filter and color_filter != "Tất cả":
            sql += " AND color = ?"
            params.append(color_filter)
        sql += " ORDER BY id DESC"
        return self.conn.execute(sql, params).fetchall()

    def export_csv(self, out_csv: Path) -> None:
        rows = self.fetch_history()
        with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "plate", "color", "vehicle_type", "confidence", "votes", "watched", "updated_at", "crop_path"])
            writer.writerows(rows)
