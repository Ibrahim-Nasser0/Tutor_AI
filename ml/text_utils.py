"""Shared Arabic and bilingual text normalization helpers."""

from __future__ import annotations

import re

ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_arabic_chars(text: str) -> str:
    """Unify Arabic letter variants (أ/إ/آ -> ا, ى -> ي, ة -> ه) and strip diacritics."""
    if not text:
        return ""
    cleaned = ARABIC_DIACRITICS_RE.sub("", text)
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_bilingual_text(text: str) -> str:
    """Lowercase and normalize Arabic characters for TF-IDF feature extraction."""
    return normalize_arabic_chars(text).lower()
