"""Small text utilities used across baseline/ML/error-id."""

from __future__ import annotations

import re
import unicodedata


_ws_re = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    return _ws_re.sub(" ", text.strip())


def remove_accents(text: str) -> str:
    """Remove Vietnamese diacritics (accent-insensitive comparison)."""
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn")
