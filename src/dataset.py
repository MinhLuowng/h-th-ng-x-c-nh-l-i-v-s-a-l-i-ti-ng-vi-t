"""PyTorch dataset for (noisy, clean) pairs.

Includes:
- TextDataset: seq2seq style (has <SOS>/<EOS>)
- TaggerDataset: same-length per-char labeling (NO <SOS>/<EOS>)  <-- NEW
"""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch.utils.data import Dataset

from src.vocab import CharVocab


class TextDataset(Dataset):
    """Seq2Seq dataset: encode() adds <SOS>/<EOS>; sequences are variable-length."""
    def __init__(self, pairs: List[Tuple[str, str]], vocab: CharVocab, max_len: int = 150):
        self.data = pairs
        self.vocab = vocab
        self.max_len = int(max_len)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src, tgt = self.data[idx]
        src_ids = self.vocab.encode(src, max_len=self.max_len)
        tgt_ids = self.vocab.encode(tgt, max_len=self.max_len)
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


class TaggerDataset(Dataset):
    """Tagger dataset: per-position classification, raw chars only (no SOS/EOS).

    IMPORTANT: assumes (src, tgt) have SAME LENGTH (after your new data generation).
    If mismatch exists, by default it drops those samples to avoid teaching nonsense.
    """
    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        vocab: CharVocab,
        max_len: int = 150,
        drop_mismatch: bool = True,
    ):
        self.vocab = vocab
        self.max_len = int(max_len)
        self.drop_mismatch = bool(drop_mismatch)

        kept: List[Tuple[str, str]] = []
        dropped = 0
        for src, tgt in pairs:
            if src is None or tgt is None:
                dropped += 1
                continue
            src = src.strip("\n")
            tgt = tgt.strip("\n")
            if not src or not tgt:
                dropped += 1
                continue

            # enforce same-length (by chars)
            if len(src) != len(tgt):
                if drop_mismatch:
                    dropped += 1
                    continue
                # fallback: align by min length
                m = min(len(src), len(tgt))
                src, tgt = src[:m], tgt[:m]

            # truncate to max_len
            if self.max_len > 0:
                src = src[: self.max_len]
                tgt = tgt[: self.max_len]

            kept.append((src, tgt))

        self.data = kept
        self.dropped = dropped

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src, tgt = self.data[idx]
        src_ids = self.vocab.encode_chars(src, max_len=self.max_len)
        tgt_ids = self.vocab.encode_chars(tgt, max_len=self.max_len)
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)
