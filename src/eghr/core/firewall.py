"""Firewall helper logic extracted from the legacy normalization driver."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

WS_RE = re.compile(r"\s+")


def firewall_primary_reason(reasons: List[str]) -> Tuple[str, str]:
    """Return the normalized primary rejection key and its detailed reason."""
    if not reasons:
        return ("unknown", "unknown")

    priority_checks = [
        ("empty_raw", lambda reason: reason == "empty_raw"),
        ("invalid_unicode", lambda reason: reason == "invalid_unicode"),
        ("translation_loop:english", lambda reason: reason == "translation_loop:english"),
        ("repetition_loop:arabic", lambda reason: reason == "repetition_loop:arabic"),
        ("repetition_loop:english", lambda reason: reason == "repetition_loop:english"),
        ("low_entropy_loop:arabic", lambda reason: reason == "low_entropy_loop:arabic"),
        ("low_entropy_loop:english", lambda reason: reason == "low_entropy_loop:english"),
        ("wps_too_high", lambda reason: reason.startswith("wps_too_high:")),
        ("wps_too_low", lambda reason: reason.startswith("wps_too_low:")),
        ("char_run", lambda reason: reason.startswith("char_run:")),
        ("char_run_any", lambda reason: reason.startswith("char_run_any:")),
        ("too_many_other_chars", lambda reason: reason.startswith("too_many_other_chars:")),
        ("hallucination_detected:raw", lambda reason: reason.startswith("hallucination_detected:raw")),
    ]

    for key, predicate in priority_checks:
        for reason in reasons:
            if predicate(reason):
                return (key, reason)

    first_reason = reasons[0]
    for base in ("wps_too_high", "wps_too_low", "too_many_other_chars", "char_run", "char_run_any"):
        if first_reason.startswith(base + ":"):
            return (base, first_reason)
    return (first_reason, first_reason)


def firewall_category_subcategory(primary_key: str, thresholds: Dict[str, Any]) -> Tuple[str, str]:
    """Map a normalized firewall reason to the report category and subcategory."""
    max_wps = thresholds.get("max_wps", None)

    if primary_key == "repetition_loop:arabic":
        return ("Repetition Loops", "Raw Transcript Loop")
    if primary_key == "repetition_loop:english":
        return ("Repetition Loops", "English Translation Loop")
    if primary_key == "translation_loop:english":
        return ("Repetition Loops", "English Translation Loop (Corrupted)")
    if primary_key == "low_entropy_loop:english":
        return ("Repetition Loops", "Low-Entropy Loop (English Translation)")
    if primary_key == "low_entropy_loop:arabic":
        return ("Repetition Loops", "Low-Entropy Loop (Raw Transcript)")
    if primary_key == "wps_too_high":
        if isinstance(max_wps, (int, float)):
            return ("Neural Collapse", f"High WPS (>{max_wps:g} w/s)")
        return ("Neural Collapse", "High WPS")
    if primary_key == "wps_too_low":
        return ("Neural Collapse", "Very Low WPS")
    if primary_key == "char_run":
        return ("Neural Collapse", "Arabic Character Run")
    if primary_key == "char_run_any":
        return ("Neural Collapse", "Character Run")
    if primary_key == "hallucination_detected:raw":
        return ("Contamination", "Hallucinated Foreign Boilerplate")
    if primary_key == "too_many_other_chars":
        return ("Contamination", "Symbol/Garbage-Heavy Transcript")
    if primary_key == "invalid_unicode":
        return ("Contamination", "Invalid Unicode")
    if primary_key == "empty_raw":
        return ("Contamination", "Empty Transcript")
    return ("Other", primary_key)


def firewall_example(primary_key: str, record: dict, detail_reason: str) -> str:
    """Build a compact human-readable example for firewall reporting."""
    raw = (
        record.get("raw_transcript")
        or record.get("raw")
        or record.get("transcript")
        or record.get("text")
        or ""
    )
    english = record.get("english_translation") or ""

    def clean(text: str, limit: int = 120) -> str:
        value = (text or "").replace("\n", " ").replace("\r", " ").strip()
        value = WS_RE.sub(" ", value)
        if len(value) > limit:
            value = value[: limit - 3] + "..."
        return value

    if primary_key == "repetition_loop:english":
        return clean(english)
    if primary_key == "repetition_loop:arabic":
        return clean(raw)
    if primary_key == "translation_loop:english":
        return clean(english)
    if primary_key in {"low_entropy_loop:english", "low_entropy_loop:arabic"}:
        source_text = english if primary_key.endswith("english") else raw
        compact = re.sub(r"[^0-9A-Za-z\u0600-\u06FF]+", "", source_text or "").lower()
        match = re.search(r"([0-9a-z؀-ۿ]{1,6})\1{10,}", compact)
        if match:
            loop = match.group(0)
            if len(loop) > 90:
                loop = loop[:87] + "..."
            return clean(f"LOOP: {loop}", limit=120)
        return clean(source_text)
    if primary_key in {"wps_too_high", "wps_too_low"}:
        value = ""
        try:
            if ":" in detail_reason:
                value = detail_reason.split(":", 1)[1]
        except Exception:
            value = ""
        core = clean(raw)
        if value:
            return clean(f"WPS={value} | {core}")
        return core
    if primary_key in {"char_run", "char_run_any"}:
        return clean(f"{detail_reason} | {clean(raw)}")
    if primary_key == "too_many_other_chars":
        return clean(raw)
    if primary_key == "invalid_unicode":
        return clean(repr(raw)[:160])
    if primary_key == "empty_raw":
        return "(empty)"
    if primary_key == "hallucination_detected:raw":
        return clean(raw)
    return clean(raw or english)


__all__ = [
    "firewall_category_subcategory",
    "firewall_example",
    "firewall_primary_reason",
]
