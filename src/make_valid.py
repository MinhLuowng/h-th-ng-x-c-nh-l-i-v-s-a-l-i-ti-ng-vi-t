from __future__ import annotations

import argparse
import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]  # .../viet_correction_seq2seq


def _resolve(p: str) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else (PROJECT_ROOT / pp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.txt", help="noisy<TAB>clean")
    ap.add_argument("--valid_out", default="data/valid.txt", help="output valid file")
    ap.add_argument("--valid_ratio", type=float, default=0.05, help="e.g. 0.05 = 5%")
    ap.add_argument("--valid_n", type=int, default=0, help="if > 0, use fixed number instead of ratio")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dedup", action="store_true", help="remove duplicate lines before sampling")
    args = ap.parse_args()

    train_path = _resolve(args.train)
    valid_path = _resolve(args.valid_out)

    if not train_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file train: {train_path}")

    # read lines (keep only noisy<TAB>clean)
    lines = []
    with train_path.open("r", encoding="utf-8") as f:
        for ln in f:
            s = ln.rstrip("\n")
            if not s.strip():
                continue
            if "\t" not in s:
                continue
            lines.append(s)

    if args.dedup:
        seen = set()
        uniq = []
        for s in lines:
            if s not in seen:
                uniq.append(s)
                seen.add(s)
        lines = uniq

    n = len(lines)
    if n == 0:
        raise RuntimeError("Train file không có dòng hợp lệ dạng noisy<TAB>clean")

    random.seed(args.seed)

    # choose how many valid
    if args.valid_n and args.valid_n > 0:
        n_valid = min(args.valid_n, n)
    else:
        if not (0.0 < args.valid_ratio < 1.0):
            raise ValueError("--valid_ratio phải nằm trong (0,1)")
        n_valid = max(1, int(n * args.valid_ratio))

    # sample without modifying train
    valid_lines = random.sample(lines, n_valid) if n_valid < n else lines

    valid_path.parent.mkdir(parents=True, exist_ok=True)
    valid_path.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")

    print(f"Train file : {train_path} ({n} lines)")
    print(f"Valid file : {valid_path} ({len(valid_lines)} lines)")
    print(f"Seed={args.seed} | valid_ratio={args.valid_ratio} | valid_n={args.valid_n}")


if __name__ == "__main__":
    main()
