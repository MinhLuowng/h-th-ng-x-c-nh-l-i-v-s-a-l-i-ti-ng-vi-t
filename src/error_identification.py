"""Error identification by diffing input vs corrected text.

Turns correction output into a list of errors:
- position (char span) in original
- wrong -> right
- type: diacritic / whitespace / character / insertion / deletion
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List

from src.utils_text import remove_accents


@dataclass
class ErrorItem:
    start: int
    end: int
    wrong: str
    right: str
    type: str
    severity: str


def _classify(wrong: str, right: str) -> str:
    if wrong == right:
        return "none"
    if wrong == "":
        return "insertion"
    if right == "":
        return "deletion"
    if any(ch.isspace() for ch in wrong + right):
        return "whitespace"
    if remove_accents(wrong) == remove_accents(right):
        return "diacritic"
    return "character"


def _severity(wrong: str, right: str) -> str:
    n = max(len(wrong), len(right))
    if n <= 1:
        return "minor"
    if n <= 3:
        return "medium"
    return "major"


def identify_errors(original: str, corrected: str) -> List[ErrorItem]:
    sm = SequenceMatcher(None, original, corrected)
    errors: List[ErrorItem] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        wrong = original[i1:i2]
        right = corrected[j1:j2]
        typ = _classify(wrong, right)
        errors.append(
            ErrorItem(
                start=i1,
                end=i2,
                wrong=wrong,
                right=right,
                type=typ,
                severity=_severity(wrong, right),
            )
        )
    return errors
