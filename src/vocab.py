"""Char-level vocab with save/load.

Supports:
- Seq2Seq encode/decode (with <SOS>/<EOS>)
- Tagger encode/decode (raw chars, no <SOS>/<EOS>)  <-- NEW
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass
class CharVocab:
    special: Sequence[str] = ("<PAD>", "<SOS>", "<EOS>", "<UNK>")

    def __post_init__(self):
        self.chars: List[str] = []
        self.stoi: Dict[str, int] = {}
        self.itos: Dict[int, str] = {}

    @property
    def pad_idx(self) -> int:
        return self.stoi["<PAD>"]

    @property
    def sos_idx(self) -> int:
        return self.stoi["<SOS>"]

    @property
    def eos_idx(self) -> int:
        return self.stoi["<EOS>"]

    @property
    def unk_idx(self) -> int:
        return self.stoi["<UNK>"]

    def __len__(self) -> int:
        return len(self.chars)

    def build(self, texts: Sequence[str]) -> None:
        charset = set()
        for t in texts:
            for c in t:
                charset.add(c)
        self.chars = list(self.special) + sorted(charset)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    # -----------------------
    # Seq2Seq encode/decode
    # -----------------------
    def encode(self, text: str, max_len: int | None = None) -> List[int]:
        """Encode for seq2seq: <SOS> + chars + <EOS>."""
        ids = [self.sos_idx]
        ids.extend(self.stoi.get(c, self.unk_idx) for c in text)
        ids.append(self.eos_idx)

        if max_len is None:
            return ids
        if max_len <= 0:
            return []
        if max_len == 1:
            return [self.sos_idx]

        ids = ids[: max_len - 1]
        if ids and ids[-1] != self.eos_idx:
            ids.append(self.eos_idx)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Decode for seq2seq: stop at <EOS>, skip <PAD>/<SOS>."""
        out = []
        for i in ids:
            i = int(i)
            if i in (self.pad_idx, self.sos_idx):
                continue
            if i == self.eos_idx:
                break
            if i == self.unk_idx:
                out.append("")  # tránh in "<UNK>" ra UI
                continue
            out.append(self.itos.get(i, ""))
        return "".join(out)

    # -----------------------
    # Tagger encode/decode (NEW)
    # -----------------------
    def encode_chars(self, text: str, max_len: int | None = None) -> List[int]:
        """Encode raw chars for tagger (NO <SOS>/<EOS>)."""
        if text is None:
            return []
        if max_len is not None and max_len > 0:
            text = text[:max_len]
        return [self.stoi.get(c, self.unk_idx) for c in text]

    def decode_chars(
        self,
        ids: Sequence[int],
        length: int | None = None,
        stop_at_pad: bool = True,
    ) -> str:
        """Decode raw chars for tagger (NO <SOS>/<EOS>)."""
        out: List[str] = []
        for j, i in enumerate(ids):
            if length is not None and j >= length:
                break
            i = int(i)
            if stop_at_pad and i == self.pad_idx:
                break
            if i in (self.sos_idx, self.eos_idx):
                continue
            if i == self.unk_idx:
                out.append("")
                continue
            out.append(self.itos.get(i, ""))
        return "".join(out)

    def save(self, path: str) -> None:
        obj = {"chars": self.chars, "special": list(self.special)}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CharVocab":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        v = cls(tuple(obj.get("special", ("<PAD>", "<SOS>", "<EOS>", "<UNK>"))))
        v.chars = obj["chars"]
        v.stoi = {c: i for i, c in enumerate(v.chars)}
        v.itos = {i: c for c, i in v.stoi.items()}
        return v
