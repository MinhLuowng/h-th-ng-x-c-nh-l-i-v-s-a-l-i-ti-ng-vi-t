import random
import unicodedata
from pathlib import Path

# =======================
# CONFIG
# =======================
CLEAN_PATH = Path("data/clean.txt")
OUT_PATH = Path("data/train.txt")

PAIRS_PER_SENT = 4          # 1 câu clean -> tạo N câu lỗi
SEED = 42                   # để chạy lại ra giống nhau

P_REMOVE_ACCENTS = 1.0      # luôn bỏ dấu (đúng yêu cầu)
P_SWAP_ADJ = 0.35           # xác suất đảo 2 ký tự kề nhau (đảo nhẹ)
P_TYPO_ONE_CHAR = 0.15      # tùy chọn: thay 1 ký tự gần giống (nhẹ) - có thể để 0.0 nếu không muốn

# Bảng thay thế ký tự "nhẹ" (không dính từ, không thêm/bớt ký tự)
# Bạn có thể chỉnh/giảm nếu muốn.
CHAR_SUBS = {
    "i": ["y"],
    "y": ["i"],
    "s": ["x"],
    "x": ["s"],
    "d": ["g"],  # nhẹ, tuỳ dữ liệu (có thể bỏ)
    "g": ["d"],  # nhẹ, tuỳ dữ liệu (có thể bỏ)
}

# =======================
# UTIL
# =======================
def remove_accents(text: str) -> str:
    """Remove Vietnamese diacritics but keep base letters and spaces."""
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def swap_adjacent_chars(t: str) -> str:
    """
    Swap 2 adjacent non-space characters.
    Keep spaces unchanged, do not change length.
    """
    idxs = [i for i in range(len(t) - 1) if t[i] != " " and t[i + 1] != " "]
    if not idxs:
        return t
    i = random.choice(idxs)
    return t[:i] + t[i + 1] + t[i] + t[i + 2:]


def substitute_one_char(t: str) -> str:
    """Substitute exactly one character using CHAR_SUBS, keep length unchanged."""
    candidates = [i for i, ch in enumerate(t) if ch in CHAR_SUBS and ch != " "]
    if not candidates:
        return t
    i = random.choice(candidates)
    ch = t[i]
    rep = random.choice(CHAR_SUBS[ch])
    return t[:i] + rep + t[i + 1:]


def make_errors(text: str) -> str:
    """
    Generate artificial errors:
    - remove accents (and lowercase)
    - optionally swap adjacent characters
    - optionally substitute one character (very light)
    IMPORTANT: never remove spaces, never add spaces, never change length.
    """
    t = text.strip()
    if not t:
        return t

    # 1) remove accents + lowercase
    if random.random() < P_REMOVE_ACCENTS:
        t = remove_accents(t)
    t = t.lower()

    # 2) swap adjacent chars (light)
    if random.random() < P_SWAP_ADJ and len(t) >= 4:
        t = swap_adjacent_chars(t)

    # 3) optional single-char substitution (light)
    if P_TYPO_ONE_CHAR > 0 and random.random() < P_TYPO_ONE_CHAR:
        t = substitute_one_char(t)

    return t


# =======================
# MAIN
# =======================
def main():
    random.seed(SEED)

    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {CLEAN_PATH}")

    with CLEAN_PATH.open("r", encoding="utf-8") as f:
        clean_sentences = [l.strip() for l in f if l.strip()]

    pairs = []
    for s in clean_sentences:
        for _ in range(PAIRS_PER_SENT):
            src = make_errors(s)
            # đảm bảo không dính từ: giữ nguyên số lượng spaces
            # (remove_accents + swap/sub không đổi spaces, nên dòng này chỉ để chắc)
            if src.count(" ") != s.count(" "):
                continue
            pairs.append((src, s))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for src, tgt in pairs:
            f.write(f"{src}\t{tgt}\n")

    print(f"Generated {len(pairs)} pairs -> {OUT_PATH}")


if __name__ == "__main__":
    main()
