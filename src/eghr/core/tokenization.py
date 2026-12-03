"""Tokenization and text-metric helpers shared across the modernized package."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from eghr.core.text_utils import AR_ANY_RANGE_RE, LATIN_LETTER_RE, has_ar_letters

# Short technical anchors that bypass the EN blacklist (mirrors _SHORT_TECH_OK in legacy monolith)
_SHORT_TECH_OK: FrozenSet[str] = frozenset({
    "id", "ok", "okay", "cs", "ip", "ai", "ui", "ux", "os", "db", "vm",
    "x", "y", "z",
    "one", "two", "three", "1", "2", "3",
})

WS_SPLIT_RE = re.compile(r"([\u00A0\t\r\n ]+)")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?؟،)])")
MULTI_SPACES_RE = re.compile(r"\s{2,}")


def strip_punct(token: str) -> Tuple[str, str, str]:
    """Split a token into (core, lead, trail) without losing internal tech punctuation."""
    if token is None:
        return "", "", ""
    value = str(token)
    if not value:
        return "", "", ""

    tech_keep_lead = set("_+.#/-$")
    tech_keep_trail = set("_+#/-$")

    end = len(value)
    start = 0
    while start < end:
        char = value[start]
        if char.isalnum() or char in tech_keep_lead:
            break
        start += 1

    stop = end
    while stop > start:
        char = value[stop - 1]
        if char.isalnum() or char in tech_keep_trail:
            break
        stop -= 1

    lead = value[:start]
    core = value[start:stop]
    trail = value[stop:]
    if not core:
        return value, "", ""
    return core, lead, trail


def _canon_en_token(token: str) -> str:
    if not token:
        return ""
    value = token.strip().replace("’", "'").replace("`", "'")
    core, _, _ = strip_punct(value)
    value = core.lower()
    value = re.sub(r"^[^a-z0-9_\-\+\.#/']+|[^a-z0-9_\-\+\.#/']+$", "", value)
    return value


def _script_bucket(char: str) -> str:
    if not char:
        return "other"
    codepoint = ord(char)
    if (
        (0x0600 <= codepoint <= 0x06FF)
        or (0x0750 <= codepoint <= 0x077F)
        or (0x08A0 <= codepoint <= 0x08FF)
        or (0xFB50 <= codepoint <= 0xFDFF)
        or (0xFE70 <= codepoint <= 0xFEFF)
    ):
        return "ar"
    if ("a" <= char.lower() <= "z") or char.isdigit() or char in {"_", "-"}:
        return "lat"
    return "other"


def split_mixed_script_core(core: str) -> List[str]:
    """Split fused Arabic+Latin tokens into script-specific parts."""
    if not core:
        return []
    has_ar = has_ar_letters(core)
    has_lat = any(("a" <= char.lower() <= "z") for char in core)
    if not (has_ar and has_lat):
        return [core]

    parts: List[str] = []
    buffer: List[str] = []
    previous: Optional[str] = None
    for char in core:
        bucket = _script_bucket(char)
        if previous in {"ar", "lat"} and bucket in {"ar", "lat"} and bucket != previous:
            if buffer:
                parts.append("".join(buffer))
                buffer = []
        buffer.append(char)
        if bucket in {"ar", "lat"}:
            previous = bucket
    if buffer:
        parts.append("".join(buffer))
    return [part for part in parts if part]


@lru_cache(maxsize=131072)
def tokenize_cores(text: str) -> Tuple[str, ...]:
    """Extract token cores in the same way as the legacy tokenizer."""
    cores: List[str] = []
    for word in WS_SPLIT_RE.split(text or ""):
        if not word or word.isspace():
            continue
        core, _, _ = strip_punct(word)
        if not core:
            continue
        parts = split_mixed_script_core(core)
        if parts:
            cores.extend(part for part in parts if part)
        else:
            cores.append(core)
    return tuple(cores)


def tokenize_preserve(text: str, split_mixed_script: bool = True) -> List[Dict[str, Any]]:
    """Tokenize while preserving punctuation placement and mixed-script splits."""
    out: List[Dict[str, Any]] = []
    for word in WS_SPLIT_RE.split(text or ""):
        if not word or word.isspace():
            continue
        core, lead, trail = strip_punct(word)
        if split_mixed_script:
            core_parts = split_mixed_script_core(core)
        else:
            core_parts = [core]

        if len(core_parts) <= 1:
            out.append({"word": word, "lead": lead, "core": core, "trail": trail, "is_space": False})
            continue

        for index, part in enumerate(core_parts):
            part_lead = lead if index == 0 else ""
            part_trail = trail if index == (len(core_parts) - 1) else ""
            out.append(
                {
                    "word": f"{part_lead}{part}{part_trail}",
                    "lead": part_lead,
                    "core": part,
                    "trail": part_trail,
                    "is_space": False,
                }
            )
    return out


def detokenize(tokens: List[str]) -> str:
    """Join tokens with the same whitespace cleanup used by the legacy code."""
    value = " ".join(tokens)
    value = SPACE_BEFORE_PUNCT_RE.sub(r"\1", value)
    value = MULTI_SPACES_RE.sub(" ", value)
    return value.strip()


def calculate_metrics(text: str, blacklist: FrozenSet[str]) -> Tuple[int, int, int]:
    """Return (Arabic count, English count, language-switch count)."""
    tokens = tokenize_cores(text)
    ar_count = 0
    en_count = 0
    switches = 0
    last_lang: Optional[str] = None

    for token in tokens:
        current_lang: Optional[str] = None
        if has_ar_letters(token):
            current_lang = "ar"
            ar_count += 1
        else:
            if (LATIN_LETTER_RE.search(token) is not None) and (AR_ANY_RANGE_RE.search(token) is None):
                lowered = _canon_en_token(token)
                if lowered and (lowered not in blacklist):
                    current_lang = "en"
                    en_count += 1

        if current_lang is not None:
            if last_lang is not None and current_lang != last_lang:
                switches += 1
            last_lang = current_lang

    return ar_count, en_count, switches


def extract_en_tokens(text: str, blacklist: FrozenSet[str], allowlist: Optional[FrozenSet[str]] = None) -> List[str]:
    """Extract English tokens using the same logic as calculate_metrics().

    allowlist: tokens that bypass the blacklist (e.g., context-aware rescued tokens).
    """
    out: List[str] = []
    for token in tokenize_cores(text):
        if has_ar_letters(token):
            continue
        # Allow pure digits (e.g., 0, 1, 300) even though they lack Latin letters
        t_stripped = token.strip()
        if t_stripped.isdigit():
            out.append(t_stripped.lower())
            continue
        if (LATIN_LETTER_RE.search(token) is None) or (AR_ANY_RANGE_RE.search(token) is not None):
            continue
        lowered = _canon_en_token(token)
        # Normalize leading hyphens (prefix-stripping artifact)
        lowered = lowered.lstrip('-–—')
        if lowered and (lowered not in blacklist or lowered in _SHORT_TECH_OK or (allowlist and lowered in allowlist)):
            out.append(lowered)
    return out

__all__ = [
    "split_mixed_script_core",
    "tokenize_cores",
    "tokenize_preserve",
    "detokenize",
    "strip_punct",
    "calculate_metrics",
    "extract_en_tokens",
]
