"""Scoring and similarity functions for Arabic-English alignment.

Extracted from the legacy normalization monolith to provide a tested,
reusable scoring layer independent of the full runtime.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from functools import lru_cache
from typing import FrozenSet

# Prefer rapidfuzz for much faster string similarity when available.
try:
    from rapidfuzz.fuzz import ratio as _rf_ratio  # type: ignore
except Exception:
    _rf_ratio = None

from eghr.core.text_utils import canon_ar

# Arabic long-vowels + glides + common vowel/diacritic marks we want to ignore
# when forming an Arabic consonant skeleton.
AR_VOWELS_AND_GLIDES: FrozenSet[str] = frozenset({
    "ا", "أ", "إ", "آ", "ٱ", "ى", "و", "ؤ", "ي", "ئ", "ة", "ء",
    "ـ",
    "\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650", "\u0651", "\u0652", "\u0670",
})

SCORE_CACHE_MAXSIZE = 65536

_CONSONANT_WEIGHTS = {
    "ق": 1.5, "غ": 1.5, "خ": 1.5, "ث": 1.5, "ذ": 1.5, "ظ": 1.5, "ض": 1.5,
}


def _jw(a: str, b: str) -> float:
    """Fast similarity proxy in [0,1].

    Historically this used difflib.SequenceMatcher. We now prefer rapidfuzz
    (if installed) for a large speedup while keeping a safe fallback.
    """
    a2 = a or ""
    b2 = b or ""
    if a2 == b2:
        return 1.0
    if _rf_ratio is not None:
        return float(_rf_ratio(a2, b2)) / 100.0
    return SequenceMatcher(None, a2, b2).ratio()


@lru_cache(maxsize=262144)
def _consonant_mask_from_canon(c: str) -> str:
    c = c or ""
    return "".join(ch for ch in c if ch not in AR_VOWELS_AND_GLIDES)


def _consonant_mask_ar(s: str) -> str:
    return _consonant_mask_from_canon(canon_ar(s))


def _length_harmony(a: str, b: str) -> float:
    la, lb = max(1, len(a.replace(" ", ""))), max(1, len(b.replace(" ", "")))
    ratio = min(la, lb) / max(la, lb)
    return 0.5 + 0.5 * ratio


@lru_cache(maxsize=8192)
def _bigrams(t: str) -> FrozenSet[str]:
    """Cached bigram set for consonant-skeleton guards in score_fn."""
    if not t or len(t) < 2:
        return frozenset()
    return frozenset(t[i : i + 2] for i in range(len(t) - 1))


def _ordered_bigrams(t: str) -> list[str]:
    if not t or len(t) < 2:
        return []
    return [t[i:i+2] for i in range(len(t)-1)]


def _score_fn_impl(gen_ar: str, surf_ar: str) -> float:
    g = canon_ar(gen_ar)
    s = canon_ar(surf_ar)

    # Weak proclitic stripping (general FP fix):
    # Egyptian Arabic future/proclitic markers like "هت/حت" can attach to Arabic verbs
    # and can also be generated as prefixes for English candidates.
    if g and len(g) >= 4 and (g.startswith("هت") or g.startswith("حت")):
        g = g[2:]
    if s and len(s) >= 4 and (s.startswith("هت") or s.startswith("حت")):
        s = s[2:]

    g_con = _consonant_mask_from_canon(g)
    s_con = _consonant_mask_from_canon(s)
    is_long = (len(g_con) >= 5) or (len(s_con) >= 5)

    if g_con and s_con:
        len_ratio = min(len(g_con), len(s_con)) / max(1, len(g_con), len(s_con))
        if len_ratio < 0.40:
            return 0.0

    set_g, set_s = set(g_con), set(s_con)
    w_sum_g = sum(_CONSONANT_WEIGHTS.get(ch, 1.0) for ch in set_g)
    w_sum_s = sum(_CONSONANT_WEIGHTS.get(ch, 1.0) for ch in set_s)
    w_inter = sum(_CONSONANT_WEIGHTS.get(ch, 1.0) for ch in set_g & set_s)

    if set_g or set_s:
        w_jacc = min(
            w_inter / max(1, w_sum_g),
            w_inter / max(1, w_sum_s),
        )
        if w_jacc < 0.40:
            return 0.0

    if set_g and set_s:
        w_prec = w_inter / max(1, w_sum_g)
        w_rec = w_inter / max(1, w_sum_s)
        mlen = max(len(set_g), len(set_s))
        if mlen >= 4:
            if w_prec < 0.75 or w_rec < 0.75:
                return 0.0
        elif mlen == 3:
            inter = len(set_g & set_s)
            prec = inter / max(1, len(set_g))
            rec = inter / max(1, len(set_s))
            if prec < 0.67 or rec < 0.67:
                return 0.0

    bg_g, bg_s = _bigrams(g_con), _bigrams(s_con)
    if bg_g or bg_s:
        bg_jacc = len(bg_g & bg_s) / max(1, len(bg_g | bg_s))
        if is_long:
            if bg_jacc < 0.10:
                return 0.0
        else:
            if bg_jacc < 0.30:
                return 0.0

    jw_raw = _jw(g, s)
    jw_cons = _jw(g_con, s_con)
    lh = _length_harmony(g, s)

    short_cons = (len(g_con) <= 2) or (len(s_con) <= 2)
    if short_cons:
        if jw_raw < 0.90:
            return 0.0
        jw_cons = 0.0

    if is_long:
        if jw_raw < 0.30:
            return 0.0
    else:
        if jw_raw < 0.45:
            return 0.0

    base = (0.85 * jw_raw + 0.15 * lh) if short_cons else (0.40 * jw_raw + 0.45 * jw_cons + 0.15 * lh)

    # Position-aware prefix bonus
    if (not short_cons) and len(g_con) >= 4 and len(s_con) >= 4:
        g_ob = _ordered_bigrams(g_con)
        s_ob = _ordered_bigrams(s_con)
        min_len = min(len(g_ob), len(s_ob))
        if min_len >= 2:
            matches = sum(1 for i in range(min_len) if g_ob[i] == s_ob[i])
            prefix_ratio = matches / min_len
            if prefix_ratio >= 0.75:
                base += 0.04
            elif prefix_ratio >= 0.50:
                base += 0.02

    # Generalized Anti-Greed (Signal-to-Noise Ratio)
    if (not short_cons) and g_con and s_con:

        def _collapse_runs(x: str) -> str:
            out = []
            prev = None
            for ch in x:
                if ch != prev:
                    out.append(ch)
                    prev = ch
            return "".join(out)

        g_cr = _collapse_runs(g_con)
        s_cr = _collapse_runs(s_con)

        if len(g_cr) >= 4 and len(s_cr) >= 4:
            len_g = len(g_cr)
            len_s = len(s_cr)

            if len_s > len_g:
                noise_ratio = (len_s - len_g) / max(1, len_g)
                if noise_ratio > 0.60 and base < 0.985:
                    return 0.0
                if noise_ratio > 0.35:
                    base -= 0.50 * noise_ratio
            elif len_g > len_s:
                missing_ratio = (len_g - len_s) / max(1, len_g)
                if missing_ratio > 0.40:
                    base -= 0.40 * missing_ratio

    if (not short_cons) and g_con == s_con and g_con:
        base += 0.02
    if g.endswith("ين") and s.endswith("ين"):
        base += 0.01
    if (" " in g) == (" " in s):
        base += 0.05
    return max(0.0, min(1.0, base))


@lru_cache(maxsize=SCORE_CACHE_MAXSIZE)
def score_fn(gen_ar: str, surf_ar: str) -> float:
    """Cached similarity score for (generated_surface, observed_surface)."""
    return _score_fn_impl(gen_ar, surf_ar)


__all__ = [
    "score_fn",
    "_score_fn_impl",
    "_jw",
    "_length_harmony",
    "_bigrams",
    "_consonant_mask_from_canon",
    "_consonant_mask_ar",
    "AR_VOWELS_AND_GLIDES",
    "SCORE_CACHE_MAXSIZE",
]
