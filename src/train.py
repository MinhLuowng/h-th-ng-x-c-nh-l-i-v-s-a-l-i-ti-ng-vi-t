"""
Train Vietnamese correction models.

DEFAULT: Tagger (BiLSTM sequence labeling) -> đúng mục tiêu "sửa, không sinh":
- OUT luôn cùng độ dài IN
- Không cần greedy/beam/EOS/top-k

Outputs:
- checkpoints/model.pt
- checkpoints/model.best.pt
- checkpoints/vocab.json

Valid (optional):
- reports Exact Match, CER, CharAcc

Run:
  python -m src.train
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from functools import partial

from src.vocab import CharVocab
from src.dataset import TaggerDataset, TextDataset
from src.model import CharTagger, Encoder, Decoder, Seq2Seq

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _fmt_time(seconds: float) -> str:
    seconds = float(seconds)
    m = int(seconds // 60)
    s = seconds - m * 60
    if m > 0:
        return f"{m}m{s:04.1f}s"
    return f"{s:.1f}s"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_pairs(path: str) -> List[Tuple[str, str]]:
    path = _resolve(path)
    pairs: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or "\t" not in s:
                continue
            a, b = s.split("\t", 1)
            a = a.strip()
            b = b.strip()
            if a and b:
                pairs.append((a, b))
    return pairs


def collate_batch(batch, pad_idx: int):
    src_seqs, tgt_seqs = zip(*batch)
    src_max = max(x.size(0) for x in src_seqs)
    tgt_max = max(x.size(0) for x in tgt_seqs)

    src_batch = torch.full((len(batch), src_max), pad_idx, dtype=torch.long)
    tgt_batch = torch.full((len(batch), tgt_max), pad_idx, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_seqs, tgt_seqs)):
        src_batch[i, : s.size(0)] = s
        tgt_batch[i, : t.size(0)] = t
    return src_batch, tgt_batch


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


@torch.no_grad()
def tagger_predict_one(
    model: CharTagger,
    vocab: CharVocab,
    device: torch.device,
    src_text: str,
    max_len: int = 150,
    lock_spaces: bool = True,
) -> str:
    model.eval()
    if src_text is None:
        return ""
    src_text = src_text[:max_len]
    ids = vocab.encode_chars(src_text, max_len=max_len)
    if not ids:
        return ""

    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(x)  # (1,T,V)
    pred = logits.argmax(dim=-1).squeeze(0).tolist()

    # enforce spaces like input (helps UI stability)
    space_id = vocab.stoi.get(" ", None)
    if lock_spaces and space_id is not None:
        for i, ch in enumerate(src_text):
            if i >= len(pred):
                break
            if ch == " ":
                pred[i] = space_id

    return vocab.decode_chars(pred, length=len(ids), stop_at_pad=False)


@torch.no_grad()
def evaluate_tagger(
    model: CharTagger,
    vocab: CharVocab,
    device: torch.device,
    valid_pairs: List[Tuple[str, str]],
    max_len: int,
    eval_n: int = 200,
    print_n: int = 3,
) -> Dict[str, Any]:
    if not valid_pairs:
        return {"n": 0, "exact": None, "cer": None, "char_acc": None, "examples": []}

    n = min(eval_n, len(valid_pairs))
    sample = random.sample(valid_pairs, n) if len(valid_pairs) > n else valid_pairs

    exact = 0
    total_edits = 0
    total_chars = 0

    char_correct = 0
    char_total = 0

    examples = []

    for src, tgt in sample:
        src2 = src[:max_len]
        tgt2 = tgt[:max_len]

        pred = tagger_predict_one(model, vocab, device, src2, max_len=max_len, lock_spaces=True)

        if pred == tgt2:
            exact += 1

        total_edits += _edit_distance(pred, tgt2)
        total_chars += max(1, len(tgt2))

        # char accuracy (same length expected)
        m = min(len(pred), len(tgt2))
        for i in range(m):
            if pred[i] == tgt2[i]:
                char_correct += 1
        char_total += max(1, len(tgt2))

        if len(examples) < print_n:
            examples.append((src2, pred, tgt2))

    cer = total_edits / total_chars
    exact_rate = exact / n
    char_acc = char_correct / char_total if char_total else 0.0

    return {"n": n, "exact": exact_rate, "cer": cer, "char_acc": char_acc, "examples": examples}


# (Optional) keep seq2seq builder if you still want it later
def build_seq2seq(vocab_size: int, emb_dim: int, enc_hid: int) -> Seq2Seq:
    enc = Encoder(vocab_size, emb_dim, enc_hid)
    dec = Decoder(vocab_size, emb_dim, enc_hid, enc_hid * 2)
    return Seq2Seq(enc, dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.txt", help="noisy<TAB>clean")
    ap.add_argument("--valid", default="data/valid.txt", help="noisy<TAB>clean (optional)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max_len", type=int, default=150)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpt_dir", default="checkpoints")

    ap.add_argument("--eval_n", type=int, default=200)
    ap.add_argument("--print_n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)

    # for Windows stability
    ap.add_argument("--num_workers", type=int, default=None)

    # you can keep this flag, but default is tagger
    ap.add_argument("--arch", choices=["tagger", "seq2seq"], default="tagger")

    args = ap.parse_args()

    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    set_seed(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    ckpt_dir = _resolve(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "model.pt"
    best_ckpt_path = ckpt_dir / "model.best.pt"
    vocab_path = ckpt_dir / "vocab.json"

    train_pairs = read_pairs(args.train)
    if not train_pairs:
        raise RuntimeError(f"No training pairs found in {_resolve(args.train)}")
    print(f"Total train pairs: {len(train_pairs)}")

    valid_pairs: List[Tuple[str, str]] = []
    valid_file = _resolve(args.valid)
    if valid_file.exists():
        valid_pairs = read_pairs(args.valid)
        print(f"Valid pairs: {len(valid_pairs)} ({valid_file})")
    else:
        print(f"Valid file not found: {valid_file} -> skip eval")

    texts = [s + t for s, t in train_pairs]
    if valid_pairs:
        texts += [s + t for s, t in valid_pairs]

    vocab = CharVocab()
    vocab.build(texts)
    vocab.save(str(vocab_path))
    print(f"Vocab size: {len(vocab)} (saved to {vocab_path})")

    # num_workers default
    if args.num_workers is None:
        num_workers = 0 if os.name == "nt" else 2
    else:
        num_workers = int(args.num_workers)

    best_cer: Optional[float] = None
    total_start = time.perf_counter()

    if args.arch == "tagger":
        dataset = TaggerDataset(train_pairs, vocab, max_len=args.max_len, drop_mismatch=True)
        if getattr(dataset, "dropped", 0) > 0:
            print(f"[TaggerDataset] Dropped mismatch pairs: {dataset.dropped}")

        loader = DataLoader(
            dataset,
            batch_size=args.batch,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=partial(collate_batch, pad_idx=vocab.pad_idx),
        )

        model = CharTagger(
            vocab_size=len(vocab),
            emb_dim=args.emb,
            hid_dim=args.hid,
            dropout=args.dropout,
            pad_idx=vocab.pad_idx,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            total_loss = 0.0

            for i, (src, tgt) in enumerate(loader):
                src = src.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                logits = model(src)  # (B,T,V)

                loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                total_loss += float(loss.item())
                if i % 100 == 0:
                    print(f"Epoch {epoch}/{args.epochs} | Batch {i}/{len(loader)} | Loss {loss.item():.4f}")

            avg_loss = total_loss / max(1, len(loader))
            epoch_time = time.perf_counter() - epoch_start

            # save latest (dict checkpoint for inference auto-detect)
            torch.save(
                {
                    "arch": "tagger",
                    "emb_dim": args.emb,
                    "hid_dim": args.hid,
                    "dropout": args.dropout,
                    "vocab_size": len(vocab),
                    "model_state_dict": model.state_dict(),
                },
                str(ckpt_path),
            )

            print(f"[DONE] Epoch {epoch}/{args.epochs} | Avg loss: {avg_loss:.4f} | Time: {_fmt_time(epoch_time)}")
            print(f"Saved checkpoint: {ckpt_path}")

            if valid_pairs:
                ev_start = time.perf_counter()
                ev = evaluate_tagger(
                    model=model,
                    vocab=vocab,
                    device=device,
                    valid_pairs=valid_pairs,
                    max_len=args.max_len,
                    eval_n=args.eval_n,
                    print_n=args.print_n,
                )
                ev_time = time.perf_counter() - ev_start

                exact_pct = ev["exact"] * 100.0
                cer = float(ev["cer"])
                char_acc_pct = float(ev["char_acc"]) * 100.0

                print(f"[EVAL] n={ev['n']} | Exact={exact_pct:.2f}% | CER={cer:.4f} | CharAcc={char_acc_pct:.2f}% | EvalTime={_fmt_time(ev_time)}")

                if best_cer is None or cer < best_cer:
                    best_cer = cer
                    torch.save(
                        {
                            "arch": "tagger",
                            "emb_dim": args.emb,
                            "hid_dim": args.hid,
                            "dropout": args.dropout,
                            "vocab_size": len(vocab),
                            "model_state_dict": model.state_dict(),
                        },
                        str(best_ckpt_path),
                    )
                    print(f"[BEST] New best CER={best_cer:.4f} -> saved {best_ckpt_path}")

                for src, pred, tgt in ev["examples"]:
                    print("-" * 60)
                    print("IN : ", src)
                    print("OUT: ", pred)
                    print("GOLD:", tgt)

    else:
        # giữ lại nếu bạn muốn train seq2seq (không khuyến nghị cho mục tiêu OUT=IN)
        dataset = TextDataset(train_pairs, vocab, max_len=args.max_len)
        loader = DataLoader(
            dataset,
            batch_size=args.batch,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=partial(collate_batch, pad_idx=vocab.pad_idx),
        )

        model = build_seq2seq(len(vocab), args.emb, args.hid).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        loss_fn = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            total_loss = 0.0

            for i, (src, tgt) in enumerate(loader):
                src = src.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                logits = model(src, tgt)  # (B, T-1, V)
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                total_loss += float(loss.item())
                if i % 100 == 0:
                    print(f"Epoch {epoch}/{args.epochs} | Batch {i}/{len(loader)} | Loss {loss.item():.4f}")

            avg_loss = total_loss / max(1, len(loader))
            epoch_time = time.perf_counter() - epoch_start

            torch.save(
                {
                    "arch": "seq2seq",
                    "emb_dim": args.emb,
                    "hid_dim": args.hid,
                    "vocab_size": len(vocab),
                    "model_state_dict": model.state_dict(),
                },
                str(ckpt_path),
            )

            print(f"[DONE] Epoch {epoch}/{args.epochs} | Avg loss: {avg_loss:.4f} | Time: {_fmt_time(epoch_time)}")
            print(f"Saved checkpoint: {ckpt_path}")

    total_time = time.perf_counter() - total_start
    print(f"\n[TRAIN DONE] Total time: {_fmt_time(total_time)}")
    if best_cer is not None:
        print(f"Best CER: {best_cer:.4f} (checkpoint: {best_ckpt_path})")


if __name__ == "__main__":
    main()
