import re

# Từ khóa quảng cáo / bảng hiệu / thông tin ngoài biển số VN
AD_KEYWORDS = {
    "SALE", "OFF", "SHOP", "STORE", "CAFE", "COFFEE", "HOTEL", "MOTEL", "SPA",
    "SALON", "TAXI", "GRAB", "SHIP", "FOOD", "MART", "BANK", "WIFI", "FREE",
    "OPEN", "CLOSED", "PROMO", "DISCOUNT", "GIAM", "GIA", "KHUYEN", "MAI",
    "BAN", "CHO", "THUE", "NHA", "DAT", "PHONG", "TRO", "LIEN", "HE", "DT",
    "SDT", "ZALO", "FB", "FACEBOOK", "TIKTOK", "WEB", "COM", "VN", "NET",
    "AUTO", "CAR", "MOTO", "GARAGE", "RUA", "XE", "SUA", "LOP", "VO", "BINH",
    "HCM", "HANOI", "SAIGON", "DANANG", "CANTHO", "VIETNAM", "QUAN", "PHUONG",
    "DUONG", "SO", "KM", "KG", "MM", "CM", "VND", "USD", "NEW", "VIP", "TOP",
}

# Mã tỉnh/thành phố Việt Nam (01 -> 99)
VN_PROVINCES = {f"{i:02d}" for i in range(11, 100)} | {
    "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"
}

NUM_FIX = {
    "O": "0", "Q": "0", "D": "0", "U": "0",
    "I": "1", "L": "1", "J": "1", "T": "1",
    "Z": "2",
    "E": "3",
    "A": "4",
    "S": "5",
    "G": "6", "B": "8",
}

ALPHA_FIX = {
    "0": "D", "1": "T", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B",
}

# Định dạng biển số Việt Nam chuẩn:
# - Ô tô / 1 dòng: 2 số tỉnh + 1-2 chữ series (vd 51A, 30K, 51LD, 80A) + 4 hoặc 5 số (vd 12345, 123.45, 1234)
# - Xe máy / 2 dòng: 2 số tỉnh + 1 chữ + 1 chữ/số (vd 59Y3, 65B1, 51MD) + 4 hoặc 5 số
VN_PLATE_PATTERNS = [
    re.compile(r"^([0-9]{2})([A-Z]{1,2}[0-9]?)([0-9]{4,5})$"),
]


def is_ad_text(raw_text: str) -> bool:
    upper = raw_text.upper()
    if any(ch in upper for ch in ["@", "HTTP", "WWW.", ".COM", ".VN", "%", "$", "₫", "★", "♥"]):
        return True
    words = re.findall(r"[A-Z]{2,}", upper)
    ad_hits = sum(1 for w in words if w in AD_KEYWORDS)
    if ad_hits >= 1 and len(re.findall(r"[0-9]", upper)) < 5:
        return True
    # Câu dài nhiều chữ (quảng cáo/banner)
    if len(words) >= 3 and len(re.sub(r"[^A-Z0-9]", "", upper)) > 11:
        return True
    return False


def _fix_province(code: str) -> str:
    chars = [NUM_FIX.get(c, c) for c in code[:2]]
    prov = "".join(chars)
    return prov if prov in VN_PROVINCES else ""


def _fix_series(series: str) -> str:
    s = series.upper()
    if len(s) == 1:
        return ALPHA_FIX.get(s[0], s[0]) if s[0].isdigit() or s[0] in ALPHA_FIX else s
    # Ký tự đầu của series luôn là chữ (trừ biển NG/NN/CV/QT đặc biệt xử lý riêng)
    c0 = ALPHA_FIX.get(s[0], s[0])
    rest = []
    for ch in s[1:]:
        if ch.isdigit() or ch in NUM_FIX:
            rest.append(NUM_FIX.get(ch, ch))
        else:
            rest.append(ch)
    return c0 + "".join(rest)


def normalize_vn_plate(raw_lines: list[str]) -> str | None:
    """Chuẩn hóa và kiểm tra nghiêm ngặt biển số xe Việt Nam.
    Trả về chuỗi chuẩn (vd: 51C-527.61, 59Y3-577.77) hoặc None nếu không phải biển VN (bỏ qua quảng cáo).
    """
    if not raw_lines:
        return None

    combined_raw = " ".join(x.strip() for x in raw_lines if x and x.strip())
    if not combined_raw or is_ad_text(combined_raw):
        return None

    # Gom các đoạn ký tự theo từng dòng trước, sau đó thử ghép 2 dòng
    cleaned_lines = []
    for line in raw_lines:
        t = re.sub(r"[^A-Za-z0-9]", "", line.upper())
        if t and not is_ad_text(line):
            cleaned_lines.append(t)

    if not cleaned_lines:
        return None

    candidates = list(cleaned_lines)
    if len(cleaned_lines) >= 2:
        # Ghép dòng trên + dòng dưới (phổ biến ở xe máy VN)
        candidates.append(cleaned_lines[0] + cleaned_lines[1])
        candidates.append("".join(cleaned_lines[:3]))
    candidates.append("".join(cleaned_lines))

    # Loại trùng giữ thứ tự
    seen = set()
    uniq_candidates = []
    for c in candidates:
        if 6 <= len(c) <= 11 and c not in seen:
            seen.add(c)
            uniq_candidates.append(c)

    for cand in uniq_candidates:
        prov = _fix_province(cand[:2])
        if not prov:
            continue

        rest = cand[2:]
        # Thử tách phần series (1-3 ký tự) và phần số (4-5 chữ số)
        for series_len in (3, 2, 1):
            if len(rest) - series_len not in (4, 5):
                continue
            series_raw = rest[:series_len]
            digits_raw = rest[series_len:]

            series = _fix_series(series_raw)
            digits = "".join(NUM_FIX.get(c, c) for c in digits_raw)

            if not digits.isdigit() or len(digits) not in (4, 5):
                continue
            if not re.match(r"^[A-Z]{1,2}[0-9]?$", series):
                continue
            # Tránh nhận nhầm chuỗi toàn số hoặc toàn chữ kiểu mã khuyến mãi
            if len(set(digits)) == 1:
                continue

            full = f"{prov}{series}{digits}"
            for pat in VN_PLATE_PATTERNS:
                if pat.match(full):
                    if len(digits) == 5:
                        formatted_digits = f"{digits[:3]}.{digits[3:]}"
                    else:
                        formatted_digits = digits
                    return f"{prov}{series}-{formatted_digits}"

    return None
