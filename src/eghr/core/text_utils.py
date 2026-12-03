"""Shared text-level utilities for Arabic and Latin script handling."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

AR_DIAC_RE = re.compile(r"[\u0610-\u061A\u0640\u064B-\u065F\u0670\u06D6-\u06ED]")
AR_SPACES_RE = re.compile(r"\s+")
AR_LETTER_RE = re.compile(
    r"[\u0621-\u063A\u0641-\u064A\u066E-\u066F\u0671-\u06D3"
    r"\u06FA-\u06FC\u06FF\u0750-\u077F\u0870-\u0887\u08A0-\u08C9"
    r"\uFB50-\uFDFF\uFE70-\uFEFC]"
)
AR_ANY_RANGE_RE = re.compile(
    r"[\u0600-\u06FF\u0750-\u077F\u0870-\u089F\u08A0-\u08FF"
    r"\uFB50-\uFDFF\uFE70-\uFEFF]"
)
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def strip_diacritics(text: str) -> str:
    """Remove Arabic diacritics and tatweel from a string."""
    return AR_DIAC_RE.sub("", text or "")


@lru_cache(maxsize=131072)
def canon_ar(text: str) -> str:
    """Normalize Arabic text into the canonical form used by the legacy aligner."""
    if not text:
        return ""
    value = unicodedata.normalize("NFC", str(text)).strip()
    value = strip_diacritics(value)
    value = value.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    value = value.replace("ة", "ه").replace("ى", "ي")
    value = value.replace("َ", "").replace("ِ", "").replace("ُ", "")
    value = AR_SPACES_RE.sub(" ", value).strip()
    return value


def has_ar_letters(text: str) -> bool:
    """Return True when a string contains Arabic letters."""
    return bool(AR_LETTER_RE.search(text or ""))


def has_latin_letters(text: str) -> bool:
    """Return True when a string contains Latin letters."""
    return bool(LATIN_LETTER_RE.search(text or ""))


__all__ = [
    "AR_ANY_RANGE_RE",
    "LATIN_LETTER_RE",
    "canon_ar",
    "has_ar_letters",
    "has_latin_letters",
    "strip_diacritics",
]
