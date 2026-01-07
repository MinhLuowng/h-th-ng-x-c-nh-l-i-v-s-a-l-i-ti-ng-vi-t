"""Rule-based baseline correction engine.

Features:
1) Normalize whitespace
2) Simple Telex patterns (dd->đ, aa->â, aw->ă, ee->ê, oo->ô, ow->ơ, uw->ư)
3) Restore diacritics per token using mapping from train clean side
   (no-accent form -> most frequent accented form)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from src.utils_text import normalize_whitespace, remove_accents


_TELEX_SIMPLE = (
    ("dd", "đ"),
    ("aa", "â"),
    ("aw", "ă"),
    ("ee", "ê"),
    ("oo", "ô"),
    ("ow", "ơ"),
    ("uw", "ư"),
)


def _apply_telex_simple(token: str) -> str:
    t = token
    for src, tgt in _TELEX_SIMPLE:
        t = t.replace(src, tgt)
    return t


def _apply_case_like(src: str, dst: str) -> str:
    """Make dst follow src casing style: ALLCAPS / Capitalized / normal."""
    if not src:
        return dst
    if src.isupper():
        return dst.upper()
    if src[0].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def build_noaccent_map_from_pairs(train_path: str = "data/train.txt") -> Dict[str, str]:
    """Build mapping from train targets (clean side): no-accent -> most frequent accented token."""
    freq: Dict[str, Dict[str, int]] = {}
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or "\t" not in s:
                continue
            _noisy, clean = s.split("\t", 1)
            for tok in clean.split():
                key = remove_accents(tok.lower())
                bucket = freq.setdefault(key, {})
                bucket[tok] = bucket.get(tok, 0) + 1

    mapping: Dict[str, str] = {}
    for key, bucket in freq.items():
        mapping[key] = max(bucket.items(), key=lambda kv: kv[1])[0]
    return mapping


@dataclass
class BaselineResult:
    corrected: str
    confidence: float
    notes: str


class RuleBasedCorrector:
    def __init__(self, noaccent_map: Optional[Dict[str, str]] = None):
        self.noaccent_map = noaccent_map or {}

    def correct(self, text: str) -> BaselineResult:
        original = text
        text = normalize_whitespace(text)
        tokens = text.split(" ") if text else []

        out_tokens = []
        changed = 0

        for tok in tokens:
            t0 = tok
            t = tok.lower()
            t = _apply_telex_simple(t)

            key = remove_accents(t)
            if key in self.noaccent_map:
                t = self.noaccent_map[key]

            t = _apply_case_like(t0, t)

            if t != t0:
                changed += 1
            out_tokens.append(t)

        corrected = " ".join(out_tokens)

        base = 0.85
        if tokens:
            frac = changed / max(1, len(tokens))
            conf = max(0.40, base - 0.50 * frac)
        else:
            conf = 1.0

        notes = f"changes={changed}"
        notes += " | telex+map" if original.strip() != corrected.strip() else " | no_change"
        return BaselineResult(corrected=corrected, confidence=conf, notes=notes)
