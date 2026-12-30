from pathlib import Path
import re
import cv2
import numpy as np

try:
    import pytesseract
except ImportError:
    pytesseract = None


class TesseractPlateOCR:
    def __init__(self, tesseract_cmd: str | None = None):
        self.available = pytesseract is not None
        if pytesseract is not None and tesseract_cmd:
            if Path(tesseract_cmd).exists():
                pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def _run_pass(self, img_gray: np.ndarray, psm: int) -> list[str]:
        if not self.available:
            return []
        config = f"--oem 3 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-"
        try:
            txt = pytesseract.image_to_string(img_gray, config=config)
        except Exception:
            return []
        lines = [re.sub(r"[^A-Za-z0-9.\- ]", "", ln).strip() for ln in txt.splitlines()]
        return [ln for ln in lines if ln]

    def read_lines(self, crop_bgr: np.ndarray, invert_for_color: bool = False) -> list[str]:
        if crop_bgr is None or crop_bgr.size == 0 or not self.available:
            return []

        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        scale = 3.0 if max(gray.shape[:2]) < 140 else 2.0
        up = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        blur = cv2.bilateralFilter(up, 7, 50, 50)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        variants = [otsu]
        if invert_for_color:
            variants.insert(0, cv2.bitwise_not(otsu))
        else:
            variants.append(cv2.bitwise_not(otsu))

        collected: list[str] = []
        for var in variants:
            for psm in (6, 11):
                lines = self._run_pass(var, psm)
                for ln in lines:
                    if ln not in collected:
                        collected.append(ln)
        return collected
