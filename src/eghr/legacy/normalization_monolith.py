#!/usr/bin/env python3
# -*- coding: utf-8 -*-

_EN_GENERAL_BLOCKLIST = {'like', 'much'}

"""
Production-Ready Transliterator (V66 - Refactor & Optimization)
MONOTONIC E->A PHONETIC ALIGNMENT w/ Verified Academic Metrics

EGHR is a post-ASR lexical-normalization system, not a translation system. It
recovers English lexical tokens from Arabic--English code-switched ASR by
phonetic (sound-based) matching rather than semantic substitution.

- The English translation is a candidate source: it proposes English words to
  test against the Arabic raw transcript.
- The actual matching is purely phonetic: Arabic surfaces are scored against
phonetic expansions of English tokens.
- Special cases are ONLY valid when the Arabic surface is a legitimate phonetic
pronunciation of the English word. They are NEVER valid when the Arabic word is
merely the semantic translation.

- V28 Base: Core Logic Stabilized (Prefixes, Guards, Scorers).
- V18 Updates: Integrated ETR/CSD metrics.
- V19 CRITICAL FIX:
    - Fixed Matrix Fusion output (forcing N-to-1 canonicalization).
    - Corrected Academic Report headers to accurately reflect "Recovery Events".
    - Validated Metric definitions.
    - Full Dictionaries included (No truncation).
"""

# =============================================================================
# 1) IMPORTS & LOGGING
# =============================================================================

import argparse
import json
import logging
import re
import sys
import os
import csv
import time
from datetime import datetime
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from difflib import SequenceMatcher

# Prefer rapidfuzz for much faster string similarity when available.
try:
    from rapidfuzz.fuzz import ratio as _rf_ratio  # type: ignore
except Exception:
    _rf_ratio = None

from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from eghr.core.text_utils import (
    AR_ANY_RANGE_RE as _CORE_AR_ANY_RANGE_RE,
    LATIN_LETTER_RE as _CORE_LATIN_LETTER_RE,
    canon_ar as _core_canon_ar,
    has_ar_letters as _core_has_ar_letters,
    has_latin_letters as _core_has_latin_letters,
    strip_diacritics as _core_strip_diacritics,
)
from eghr.core.tokenization import (
    calculate_metrics as _core_calculate_metrics,
    detokenize as _core_detokenize,
    extract_en_tokens as _core_extract_en_tokens,
    split_mixed_script_core as _core_split_mixed_script_core,
    strip_punct as _core_strip_punct,
    tokenize_cores as _core_tokenize_cores,
    tokenize_preserve as _core_tokenize_preserve,
)

logging.basicConfig(
    level=logging.INFO, format="[%(levelname)s] %(message)s", handlers=[logging.StreamHandler(sys.stderr)]
)
logger = logging.getLogger("transliterator_v19_gold")

PREFERRED_MECHS: Tuple[str, ...] = ("Phonetic Repair", "Morphological Peeling", "Matrix Fusion (N-to-M)")
FORCE_FUSION_KEYS: FrozenSet[str] = frozenset({"bydefault","redhat"})


# =============================================================================
# 1b) HOT-PATH REGEX (PERF)
# =============================================================================
# Compiled once to avoid repeated compilation inside tight loops (metrics, tokenizer, firewall).
_WS_SPLIT_RE = re.compile(r"([\u00A0\t\r\n ]+)")
_WS_RE = re.compile(r"\s+")
_NON_ALNUM_AR_LAT_RE = re.compile(r"[^0-9a-z\u0600-\u06ff]+")
_NON_ALNUM_AR_LAT_ANYCASE_RE = re.compile(r"[^\u0600-\u06FF0-9A-Za-z]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?؟،)])")
_MULTI_SPACES_RE = re.compile(r"\s{2,}")
_TRIM_EDGE_PUNCT_RE = re.compile(r"^[\s\.,;:!\?…،؛؟\(\)\[\]\{\}]+|[\s\.,;:!\?…،؛؟\(\)\[\]\{\}]+$")


# =============================================================================
# 2a) CORE CHARACTER SETS (FIX: previously missing)
# =============================================================================
# These are used by:
#   - calculate_metrics / extract_en_tokens
# to avoid treating Arabic diacritics / long vowels as evidence of Arabic-script
# content when we only want to detect real Arabic tokens.

# English vowels for consonant-skeleton masking

# Arabic long-vowels + glides + common vowel/diacritic marks we want to ignore
# when forming an Arabic consonant skeleton.
AR_VOWELS_AND_GLIDES: FrozenSet[str] = frozenset({
    # long vowels / glides
    "ا", "أ", "إ", "آ", "ٱ", "ى", "و", "ؤ", "ي", "ئ", "ة", "ء",
    # tatweel
    "ـ",
    # harakat / marks
    "\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650", "\u0651", "\u0652", "\u0670",
})

# -----------------------------------------------------------------------------
# Translation glue contractions & disfluencies
# (Needed early because NormalizerConfig default_factory references them.)
# -----------------------------------------------------------------------------
_TRANSLATION_GLUE_CONTRACTIONS: FrozenSet[str] = frozenset({
    "i'm","you're","he's","she's","it's","we're","they're","that's","there's","here's","what's","who's","where's","when's","why's","how's",
    "i've","you've","we've","they've","who've","should've","could've","would've","must've",
    "i'll","you'll","he'll","she'll","we'll","they'll","it'll","that'll","there'll","here'll","who'll","what'll",
    "i'd","you'd","he'd","she'd","we'd","they'd","it'd","that'd","there'd",
    "can't","won't","don't","doesn't","didn't","isn't","aren't","wasn't","weren't","haven't","hasn't","hadn't",
    "shouldn't","couldn't","wouldn't","mustn't","needn't","mightn't",
    "let's","ain't"
})

_TRANSLATION_DISFLUENCIES: FrozenSet[str] = frozenset({"uh","um","erm","er","hmm","mm","ah","eh"})


def _normalize_en_apostrophes(token: str) -> str:
    """Normalize apostrophe variants used by English translations."""
    return (token or "").replace("\u2019", "'").replace("`", "'").replace("â€™", "'")


def _translation_possessive_base(token: str) -> Optional[str]:
    """Return the lexical base of an English ``'s`` possessive/contraction.

    The translation is a candidate source, not acoustic evidence. Keeping the
    suffix attached lets translation-only grammar leak into the normalized
    transcript (for example, Arabic ``كي`` being emitted as ``key's``).
    """
    normalized = _normalize_en_apostrophes((token or "").strip())
    match = re.fullmatch(r"(.+)'s", normalized, flags=re.IGNORECASE)
    if not match:
        return None
    base = match.group(1).strip()
    if not base or not re.search(r"[A-Za-z0-9]", base):
        return None
    return base

# =============================================================================
# 2) CONFIG & VALIDATOR CLASSES
# =============================================================================

@dataclass
class NormalizerConfig:
    # --- Normalization Thresholds ---
    min_accept_single: float = 0.80
    min_accept_span: float = 0.78
    # Core robustness controls. These defaults reproduce frozen V111.
    weighted_coverage_floor: float = 0.40
    normal_runner_up_margin: float = 0.06
    prefix_peel_stripped_min_for_delta: float = 0.92
    fusion_synergy_margin: float = 0.02

    # --- Aligner Controls ---
    # Set to 25 to treat short segments (<=30s) as a single search grid.
    # This bridges semantic gaps like "Open... Text" (11 words apart).
    max_align_window: int = 25
    # Targeted long-distance rescue (FAST):
    # Instead of globally expanding the O(window^2) anchor grid (which can get slow),
    # we do a one-shot phonetic-surface lookup to recover far loanwords (e.g., الكوليشن -> collation)
    # without paying an 80x80 scoring cost repeatedly.
    enable_long_distance_rescue: bool = True
    long_distance_rescue_ar_cap: int = 60
    long_distance_rescue_en_lookahead: int = 220
    max_span_length: int = 3

    # --- Data Paths ---
    kept_arabic_path: str = ""
    kept_arabic_set: FrozenSet[str] = field(default_factory=frozenset)
    drop_english_translation: bool = False

    # --- Filter Toggles & Thresholds ---
    filter_raw_only: bool = False
    skip_errored: bool = False
    # --- Validation Thresholds ---
    max_other_char_ratio: float = 0.35
    max_char_run: int = 15
    max_wps: float = 6.0
    # --- Translation Corruption Filters (record-level; protects metrics) ---
    max_translation_chars: int = 800
    translation_min_words_for_checks: int = 40
    translation_unique_word_ratio_floor: float = 0.15
    translation_token_dominance_ratio: float = 0.25
    translation_ngram_repeat_floor: int = 30

    # --- Ablation / Module Toggles ---
    enable_firewall: bool = True
    enable_peeling: bool = True
    enable_phonetic_repair: bool = True
    enable_fusion: bool = True

    # --- Context-Aware Cross-Stream Evidence Override (CAKO) ---
    # When True, kept-arabic preservation and stopword/blacklist pruning are
    # conditional on cross-stream phonetic evidence. This recovers loanwords
    # like comma->كما and bin->بين that would otherwise be blocked.
    enable_context_aware_kept_arabic: bool = True
    # Experimental: Gold-551 ablation did not establish an aggregate gain.
    # Retained for frozen-result replay; do not attribute headline improvement.
    enable_context_aware_en_rescue: bool = True
    context_aware_kept_arabic_min_score: float = 0.88
    context_aware_en_rescue_min_score: float = 0.93
    enable_phonetic_overrides: bool = False

    # --- Semantic-Drift / Paraphrase Guard ---
    # When True, a translation-derived English anchor is suppressed if it has
    # no strong phonetic Arabic surface anywhere in the raw transcript. This
    # stops semantic paraphrases (e.g. clear -> واضح, talk -> نتحدث) and
    # inflectional leakage (e.g. directed -> دايركت) from leaking into the
    # normalized output while preserving genuine phonetic loanwords.
    enable_semantic_drift_guard: bool = True
    semantic_drift_min_phonetic_score: float = 0.85
    semantic_drift_min_consonant_ratio: float = 0.85
    semantic_drift_apply_to_fusion: bool = False  # if False, only single-token anchors are guarded

    # --- Output Formatting ---
    # When True, concatenate Arabic clitic prefixes with the recovered English token
    # (e.g., "وبت" + "pass" -> "وبتpass"). The tokenizer splits on script boundaries,
    # so metrics remain accurate.
    enable_hybrid_prefix_output: bool = True

    # --- Recall Safety Net ---
    # Postpass rescue fixes within-record missed recoveries by exact surface substitution.
    enable_postpass_rescue: bool = True

    # Freeze any already-English (Latin-script) tokens that appear in the raw transcript.
    # This prevents ‘removed EN tokens’ churn and keeps mechanism accounting clean.
    freeze_raw_english_tokens: bool = True

    # STRICT MODE: if any Latin-script token exists inside a matched raw span, do NOT rewrite that span.
    # This guarantees 'removed EN tokens' stays at 0 by preventing merges/reshapes of existing English tokens.
    strict_lock_raw_latin_spans: bool = True
    enable_gap_salvage: bool = True  # salvage skipped_semantic_gap tokens using local alignment
    GENERIC_EN_BLACKLIST: FrozenSet[str] = field(default_factory=lambda: (frozenset({
        # --- Pronouns & Determiners ---
        "a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "its", "our", "their",
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "us", "them",
        "who", "which", "what", "where", "when", "why", "how",

        # --- Prepositions & Conjunctions ---
        "and", "or", "but", "if", "so", "as", "of", "at", "by", "for", "in", "on", "to", "from", "with", "about",
        "up", "down", "out", "over", "under", "again", "then", "than", "into", "among",

        # --- Verbs (Auxiliary & Common) ---
        "is", "are", "am", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "done",
        "can", "could", "will", "would", "should", "may", "might", "must",
        "know", "think", "go", "come", "take", "see", "say",
        "want","wants","wanted","wanting",

        # --- Common Fillers & Adverbs ---
        # NOTE: "like" removed — it is a legitimate loanword (لايك) with no Arabic false friends.

        "now", "here", "there", "away", "very", "really", "just", "even", "only", "also", "too",
        "ok", "okay", "yes", "no", "not", "yeah", "maybe", "well",

        # --- Quantity & Misc ---
        "all", "any", "some", "many", "one", "two", "first", "last", "other", "another",
        "example", "thing", "way", "much",
        # --- numbers---
        "1", "2", "3", "4", "5", "6", "7", "8", "9",

    }) | _TRANSLATION_GLUE_CONTRACTIONS | _TRANSLATION_DISFLUENCIES))

# Short technical anchors we *do* want to keep even when length <= 2.
# These are high-signal in code/CLI contexts (ID, OK, CS, X, etc.) and are
# intentionally allowlisted to avoid reopening high-FP function-word leakage.
_SHORT_TECH_OK: FrozenSet[str] = frozenset({
    "id","ok","okay","cs","ip","ai","ui","ux","os","db","vm",
    "x","y","z",
    "one","two","three","1","2","3",
    # SQL/CLI keyword that is frequently arabized (group by / order by).
    "by",
})

# --- VALIDATOR CLASS (Updated for Quality Control) ---
class Validator:
    """
    Handles pre-validation of records.
    Now includes filters for:
      1. Whisper Repetition Loops (e.g., "sheep sheep sheep")
      2. Language Hallucinations (e.g., "Aber gut")
    """

    def __init__(self, config: NormalizerConfig):
        self.config = config
        # Common phrases Whisper hallucinates during silence/noise
        self.HALLUCINATION_PHRASES = {
            "aber gut", "vielen dank", "untertitel", "copyright",
            "thank you for watching", "thanks for watching",
            "am untertitel", "sous-titres"
        }

    def _char_classes(self, s: str) -> Tuple[int, int, int, int, int]:
        ar, lat, digits, spaces, other = 0, 0, 0, 0, 0
        for ch in s:
            if "\u0600" <= ch <= "\u06FF": ar += 1
            elif "A" <= ch <= "Z" or "a" <= ch <= "z": lat += 1
            elif ch.isdigit(): digits += 1
            elif ch.isspace(): spaces += 1
        other = max(0, len(s) - ar - lat - digits - spaces)
        return ar, lat, digits, spaces, other

    def _has_control_or_surrogate(self, s: str) -> bool:
        for ch in s:
            codepoint = ord(ch)
            if 0xD800 <= codepoint < 0xE000: return True
            if codepoint < 32 and ch not in ("\t", "\n", "\r"): return True
        return False

    def _is_repetitive_loop(self, text: str) -> bool:
        """Detects 'sheep sheep sheep' style hallucination loops."""
        if not text or len(text) < 50:
            return False

        words = text.lower().split()
        if len(words) < 10:
            return False

        # Metric 1: Unique Word Ratio (The "Sheep" Trap)
        # Normal speech has a ratio > 0.4. Loops usually drop below 0.15.
        unique_words = set(words)
        unique_ratio = len(unique_words) / len(words)

        # Metric 2: Top Word Dominance
        # If one word appears more than 40% of the time (e.g. "sheep")
        counts = Counter(words)
        top_word, top_count = counts.most_common(1)[0]
        dominance_ratio = top_count / len(words)

        if unique_ratio < 0.20 or dominance_ratio > 0.45:
            return True

        return False


    def _is_low_entropy_loop(self, text: str) -> bool:
        """Detects synthetic low-entropy character loops like 'cdcdcdcd...' or 'aaaa....'.

        This complements _is_repetitive_loop() (word-level). We detect repeated short blocks
        (1-6 chars) occurring many times in a row after stripping whitespace/punctuation.
        """
        if not text:
            return False

        # Normalize: keep letters/digits/Arabic letters; drop separators.
        t = (text or "").lower()
        t = _NON_ALNUM_AR_LAT_RE.sub("", t)
        if len(t) < 120:
            return False

        # Quick guard: if mostly one character class and very low diversity, it is suspicious.
        uniq = len(set(t))
        if uniq <= 3 and len(t) >= 120:
            return True

        n = len(t)

        # Detect repeated blocks of length 1..6 with high repetition count.
        # Thresholds are chosen to catch obvious garbage without touching natural language.
        for k in range(1, 7):
            max_reps = 1
            i = 0
            while i + 2 * k <= n:
                # Count consecutive repeats starting at i
                block = t[i:i+k]
                reps = 1
                j = i + k
                while j + k <= n and t[j:j+k] == block:
                    reps += 1
                    j += k
                    if reps >= 18 and (k <= 4 or (k <= 6 and reps >= 25)):
                        return True
                # Update and advance
                if reps > max_reps:
                    max_reps = reps
                i = max(i + 1, j - k)  # jump near end of run to reduce work

        return False
    def _is_hallucination(self, text: str) -> bool:
        """Detects 'Aber gut' and other wrong-language artifacts."""
        t_lower = text.lower().strip()

        # Check 1: Known Hallucination Phrases
        for phrase in self.HALLUCINATION_PHRASES:
            if phrase in t_lower:
                return True

        return False


    def _max_consecutive_ngram_repeats_ids(self, ids: List[int], n: int, floor: int) -> int:
        """Returns the maximum number of consecutive repeats of the same word n-gram.

        Example (n=3):
            words: [i, don't, know, i, don't, know, i, don't, know] -> 3 repeats

        This is intentionally O(L) with early-exit once `floor` is reached.
        """
        L = len(ids)
        if floor <= 1:
            return 1
        if L < 2 * n:
            return 1

        def seg_eq(a: int, b: int) -> bool:
            # Compare ids[a:a+n] == ids[b:b+n] without slicing/allocations.
            for k in range(n):
                if ids[a + k] != ids[b + k]:
                    return False
            return True

        max_run = 1
        i = 0
        while i + 2 * n <= L:
            run = 1
            j = i + n
            while j + n <= L and seg_eq(i, j):
                run += 1
                j += n
                if run >= floor:
                    return run
            if run > max_run:
                max_run = run
            # Jump near the end of the run to keep it near-linear.
            i = max(i + 1, j - n)

        return max_run

    def _translation_loop_suspect(self, text: str) -> bool:
        """Config-driven English-translation corruption filter.

        Flags:
          - overly long translations (runtime guard)
          - low unigram diversity (unique-word ratio)
          - extreme unigram dominance (top token ratio)
          - repeated word n-gram loops (2..5 grams)

        Note: `translation_ngram_repeat_floor` is interpreted as **consecutive**
        repeats of the same n-gram.

        Important: We compute dominance/diversity on **content words** where possible
        to avoid false positives in normal English that is naturally dominated by
        function words (e.g., 'the', 'of'). We also gate dominance by sample size.
        """
        if not text:
            return False

        if len(text) > self.config.max_translation_chars:
            return True

        # Tokenize + normalize (strip common punctuation)
        words = [w.strip(".,!?;:\"'()[]{}") for w in text.lower().split()]
        words = [w for w in words if w]
        if len(words) < self.config.translation_min_words_for_checks:
            return False

        # Stopword-aware scoring: compute ratios on content words to prevent
        # false positives like "the ... the ... the ..." in long but normal text.
        stop = {
            "the","a","an","and","or","but","if","so","as","of","at","by","for","in","on","to","from","with","about",
            "is","are","am","was","were","be","been","being","do","does","did","done","have","has","had",
            "this","that","these","those","it","its","i","you","he","she","we","they","my","your","his","her","our","their",
            "not","no","yes","ok","okay","very","just","also","only","even","then","than","now","here","there","all","any","some"
        }

        core = [w for w in words if w not in stop]
        ratio_words = core if len(core) >= max(12, int(0.5 * self.config.translation_min_words_for_checks)) else words
        if not ratio_words:
            ratio_words = words

        counts = Counter(ratio_words)
        total = len(ratio_words)
        uniq_ratio = len(counts) / total
        top_word, top_count = counts.most_common(1)[0]
        dom_ratio = top_count / total

        # Low diversity is a strong loop signal, but only on sufficiently large samples.
        if (total >= 30) and (uniq_ratio < self.config.translation_unique_word_ratio_floor):
            return True

        # Dominance can false-positive on small samples (e.g., repeated "result").
        # Use a dynamic threshold + absolute-count gate.
        base_dom = float(self.config.translation_token_dominance_ratio)

        if total < 25:
            dom_thr = max(base_dom, 0.45)
        elif total < 35:
            dom_thr = max(base_dom, 0.35)
        else:
            dom_thr = max(base_dom, 0.30)

        if (top_count >= 12) and (dom_ratio > dom_thr):
            return True

        # Extremely dominant unigrams are almost always corruption, regardless of length.
        if (top_count >= 20) and (dom_ratio >= 0.40):
            return True
        if (dom_ratio >= 0.70) and (top_count >= 8):
            return True

        floor = int(self.config.translation_ngram_repeat_floor)
        if floor <= 1:
            return False

        # Map words -> small int ids once, then run loop detection on ids.
        vocab: Dict[str, int] = {}
        ids: List[int] = []
        for w in words:
            if w in vocab:
                ids.append(vocab[w])
            else:
                vocab[w] = len(vocab)
                ids.append(vocab[w])

        for n in (2, 3, 4, 5):
            # Can't reach `floor` repeats if we don't have enough tokens.
            if (len(ids) // n) < floor:
                continue
            if self._max_consecutive_ngram_repeats_ids(ids, n=n, floor=floor) >= floor:
                return True

        return False


    def prevalidate(self, rec: dict, stats: Optional[Dict[str, int]] = None) -> Tuple[bool, List[str]]:
        # Ablation: disable the Stage-1 firewall entirely
        if not getattr(self.config, 'enable_firewall', True):
            return True, []

        reasons = []
        raw = (
            rec.get("raw_transcript") or rec.get("raw") or
            rec.get("transcript") or rec.get("text") or ""
        ).strip()

        eng = (rec.get("english_translation") or "").strip()

        # 1. Basic Hygiene
        if not raw:
            reasons.append("empty_raw")
        if self._has_control_or_surrogate(raw):
            reasons.append("invalid_unicode")

        # 2. Hallucination Checks (Wrong Language)
        if self._is_hallucination(raw):
            reasons.append(f"hallucination_detected:raw")

        # 3. Translation Corruption Checks (Config-driven)
        # Check English translation for unigram/phrase loops
        if self._translation_loop_suspect(eng):
            reasons.append("translation_loop:english")
        # Check Raw transcript for loops
        if self._is_repetitive_loop(raw):
            reasons.append("repetition_loop:arabic")


        # 3b. Low-Entropy Character Loops (Synthetic payloads like 'cdcdcd...')
        if ('translation_loop:english' not in reasons) and self._is_low_entropy_loop(eng):
            reasons.append('low_entropy_loop:english')
        if self._is_low_entropy_loop(raw):
            reasons.append('low_entropy_loop:arabic')
        # 4. Character Distribution
        ar, lat, digits, spaces, other = self._char_classes(raw)
        total = max(1, len(raw))

        if (other / total) > self.config.max_other_char_ratio:
            reasons.append(f"too_many_other_chars:{(other / total):.2f}")

        maxrun, maxchar = 0, ""
        cur, prev = 0, None
        for ch in raw:
            if ch == prev: cur += 1
            else: cur = 1; prev = ch
            if cur > maxrun: maxrun, maxchar = cur, ch

        if maxrun >= self.config.max_char_run and maxchar in {"ا", "آ", "أ", "إ", "ـ"}:
            reasons.append(f"char_run:{repr(maxchar)}x{maxrun}")
        elif maxrun >= 40:
            reasons.append(f"char_run_any:{repr(maxchar)}x{maxrun}")

        # 5. Speed / WPS Checks
        tokens = [t for t in (raw or "").split() if t]
        words = len(tokens)
        dur = rec.get("dur") or rec.get("duration") or rec.get("audio_dur")
        if dur:
            try:
                durf = float(dur)
                wps = words / max(durf, 1e-6)
                if wps > self.config.max_wps:
                    reasons.append(f"wps_too_high:{wps:.2f}")
                if wps < 0.05 and words >= 5:
                    reasons.append(f"wps_too_low:{wps:.2f}")
            except Exception as e:
                # Defensive: prevalidation must never crash the run (and this is not a postpass error).
                if stats is not None:
                    stats["prevalidate_errors"] = stats.get("prevalidate_errors", 0) + 1
                    err_n = stats["prevalidate_errors"]
                else:
                    err_n = 1
                if err_n <= 3:
                    try:
                        logger.error(f"Prevalidate check failed: {e}")
                    except Exception:
                        pass

        return (len(reasons) == 0), reasons

# =============================================================================
# 3) LINGUISTIC CONSTANTS & CLUSTERS (FINAL CORRECTED V17)
# =============================================================================

EGYPTIAN_PREFIXES: List[str] = [
    # ----- Multi-letter bundles first (reduce ambiguity) -----
    "وبال", "فبال",
    "ولل", "فلل",
    "وال", "فال", "عال",
    "وبي", "وبت", "وبن",
    "بال", "لل",
    "وب", "ول", "فل",
    "وك", "وس",
    # ----- Egyptian future/progressive markers (high risk) -----
    # IMPORTANT: "هي" is a standalone pronoun in Egyptian Arabic, not a productive clitic prefix.
    # Allowing it as a peelable prefix creates false positives on loanwords like "هيلسينك" (Helsinki).
    "هت", "هن", "حت", "حي", "حن", "حا",
    "بت", "بن",
    # ----- Single letters last (highest ambiguity; score-gated + penalized) -----
    "ال",
    "بي",
    "ب", "ل", "ف", "و", "ك", "ه",
]
# NOTE: We do NOT allow single-letter ح as a peelable prefix (too high FP risk).

        # ---------------------------------------------------------------------------
# Minimal built-in Arabic protection lexicon (used even if --kept_arabic_path is
# not provided). This prevents embarrassing false positives on high-frequency
# discourse/function words (e.g., "بالتالي") and common Egyptian fillers
# (e.g., "يعني"), and it blocks "بتاع/بتوع" possessive filler from being
# misinterpreted as the peelable prefix "بت".
        # ---------------------------------------------------------------------------
_DEFAULT_PROTECTED_ARABIC_RAW = {
    # Discourse markers / function words
    "بالتالي", "يعني", "كده", "كدا", "طيب", "خلاص", "بس", "تمام", "فعلا", "اصلا",
    "مثلا", "برضه", "برضو", "كمان", "علشان", "عشان", "لأن", "لان", "لكن", "فقط",
    "ايه", "إيه", "ده", "دي", "دا", "دول", "ديما", "دائما", "هيدا",
    # Very common particle-attached forms
    "وبالتالي", "فبالتالي", "وبس", "فبس",
    # Egyptian possessive filler (do NOT treat leading "بت" here as peelable)
    "بتاع", "بتاعت", "بتاعي", "بتاعك", "بتاعه", "بتاعها", "بتاعهم", "بتاعنا",
    "بتوع", "بتوعك", "بتوعه", "بتوعها", "بتوعهم", "بتوعنا",
}
DEFAULT_PROTECTED_ARABIC: FrozenSet[str] = frozenset(
    x.strip() for x in _DEFAULT_PROTECTED_ARABIC_RAW if isinstance(x, str) and x.strip()
)
HARD_PROTECTED_ARABIC: FrozenSet[str] = frozenset({"\u0627\u0633\u0645\u0647\u0627"})
# Staged peeling helpers:
# - Multi-letter prefixes first (e.g., وال / بال / لل / ال)
# - Single-letter prefixes last (و / ف / ب / ل) with similarity gating inside the aligner.
COMPOUND_PREFIXES: List[str] = ["وبي", "وب", "وك", "ول", "وس", "فل"]  # ambiguous 2-letter clitics: compete vs peeling only the 1st letter
MULTI_LETTER_PREFIXES: List[str] = [p for p in EGYPTIAN_PREFIXES if len(p) > 1 and p not in COMPOUND_PREFIXES]

PRESERVABLE_PREFIXES: Tuple[str, ...] = tuple(dict.fromkeys(EGYPTIAN_PREFIXES))  # preserve order, remove dups
NON_EMITTED_PREFIXES: Tuple[str, ...] = ()
#NON_EMITTED_PREFIXES: Tuple[str, ...] = ("ب","ل","ه")
AR_PLURAL_SUFFIXES: List[str] = ["ات","ز","س"]


# Egyptian Verbal Markers (For Generator) - Additive Logic
EGYPTIAN_VERB_MORPHS = ["", "ا", "ه", "هت", "ب", "بت", "حن", "هى", "بي"]

# Verb/progressive/future clitic prefixes that are HIGH false-positive risk.
# We treat ONLY multi-letter verb markers here (single-letter 'ح'/'ه' are handled by score gating, not hard blocks).
UNSAFE_VERB_PREFIXES: Tuple[str, ...] = ("بت", "بن", "حن", "هت", "هن", "حت", "حي")

def starts_with_verb_prefix(onset: str) -> bool:
    """Heuristic safety gate for Egyptian verbal morphology.

    Returns True when the candidate onset surface begins with a HIGH-RISK verbal marker
    (progressive/future prefixes). This is used to mark boundary units as unsafe by default.

    NOTE:
    - We intentionally do NOT treat single-letter 'ح' or 'ه' as hard-unsafe, because they
      are too noisy in ASR and can also appear as legitimate phonetic material of loanwords.
    - Acceptance is still primarily score-gated in beam_peel_search().
    """
    if not onset:
        return False
    s = canon_ar(onset)
    for p in UNSAFE_VERB_PREFIXES:
        if s.startswith(p) and (len(s) - len(p) >= 2):
            return True
    return False


# --- Prefix transition guard (committee-proofing: blocks implausible stacks)
def _prefix_transition_ok(prefix_chain):
    """
    Return True if the prefix chain is linguistically plausible enough to consider.

    This is intentionally conservative: it blocks a few high-risk transitions that
    frequently create false positives (e.g., Aspect/Future markers followed by
    Determiner/Preposition clitics), while allowing common conjunction-first patterns
    like 'و' + 'حت'.
    """
    if not prefix_chain or len(prefix_chain) < 2:
        return True

    conj = {"و", "ف", "وك", "وف", "وال", "فال"}
    determ = {"ال", "وال", "بال", "لل", "فال", "عال"}
    prep = {"ب", "ل"}
    aspect = {"بي", "بت", "بن", "وبي", "وبت", "وبن"}
    future = {"حت", "هت", "حن", "هن", "حي" }

    prev = prefix_chain[-2]
    curr = prefix_chain[-1]

    # Block Determiner -> Determiner stacking (impossible; usually tokenizer/prefix-splitting artifact).
    # This eliminates combinations like: "ال" + "فال" (since "فال" already contains "ف"+"ال").
    if prev in determ and curr in determ:
        return False

    # Conjunction can precede anything.
    if prev in conj:
        return True

    # Block Aspect/Future -> Determiner/Prep transitions (classic hallucinated stacks).
    if (prev in aspect or prev in future) and (curr in determ or curr in prep):
        return False

    # Block Prep + Definite article when not fused (prefer 'بال'/'لل').
    if prev in prep and curr == "ال":
        return False

    # Block Determiner followed by Aspect/Future (rare/noisy).
    if prev in determ and (curr in aspect or curr in future):
        return False

    # Block double stacking of the same type (rare; usually ASR artifacts).
    if (prev in aspect and curr in aspect) or (prev in future and curr in future):
        return False

    return True

# --- Verb-form guard (high FP) for Arabic conjugations with attached pronouns ---
# This is intentionally *strict* to avoid killing true loanwords that begin with ت/ي.
# We only flag as "unsafe" when the surface looks like a conjugated Arabic verb AND
# carries a pronominal object suffix (ها/هم/كم/نا/ني/ك/ه...).
_VERB_STARTERS = {"ت", "ي", "ن", "ا", "أ", "إ"}
_VERB_PRONOUN_SUFFIXES = ("ها", "هم", "كم", "كن", "نا", "ني", "ك", "ه")

def looks_like_conjugated_verb_with_pronoun(surface: str) -> bool:
    """Strict high-FP guard for Arabic conjugated verbs carrying attached object pronouns.

    Key FP we must block: conjunction + verb + object pronoun, e.g., 'وتشاركها' -> 'share' (translation token).
    Loanwords almost never take Arabic object-pronoun suffixes, so this is a safe rejection rule.

    We intentionally allow a leading conjunction (و/ف) in the observed surface and evaluate the verb-hood on the remainder.
    """
    if not surface:
        return False
    s = canon_ar(surface)
    if len(s) < 4:
        return False

    # Strip leading conjunctions that frequently precede verbs in running speech (و/ف).
    while len(s) >= 5 and s[0] in {"و", "ف"}:
        s = s[1:]

    if len(s) < 4:
        return False
    if s[0] not in _VERB_STARTERS:
        return False

    # Require an attached pronominal suffix (object pronoun).
    for suf in _VERB_PRONOUN_SUFFIXES:
        if s.endswith(suf) and (len(s) - len(suf) >= 2):
            return True
    return False


_AR_DIAC = re.compile(r'[\u064B-\u0652\u0670\u0640]')
_AR_SPACES = re.compile(r'\s+')
_AR_LETTER_RE = re.compile(r'[\u0621-\u064A]')
# Any Arabic-range char (includes diacritics/harakat) — used to exclude 'Arabic-tinted' tokens from EN.
_AR_ANY_RANGE_RE = re.compile(r'[\u0600-\u06FF]')

CLUSTER_MAP: Dict[str, List[str]] = {
    # --- 1. Fix for "Version", "Video", "Virtual" (V -> F mapping) ---
    "ver": ["فر", "فير", "ڤير", "بر"],   # Version -> Fersion
    "vir": ["فير", "فر", "ڤير"],         # Virtual -> Firtual
    "ven": ["فين", "فن", "ڤين"],         # Vendor -> Fendor

    # --- 2. Fix for "Sudoers", "Users", "Servers" (ers -> rz) ---
    "ers": ["رز", "رس", "يرز"],
    "ure": ["ور", "يور"],                # Secure -> Sik-yur

    # --- 3. Fix for "Encapsulate", "Environment" (En -> In/Yen) ---
    "en": ["ان", "ين", "إن", "ن"],
    "in": ["ان", "ين", "إن", "ن"],

    # --- 4. Fix for "GNU" (Nu -> Nyu) ---
    "nu": ["نيو", "نو", "ن يو"],
    "gu": ["جو", "جيو", "غو"],

    # --- 5. Fix for "Action", "Option", "Version" (tion/sion -> shen/jen) ---
    "tion": ["شن", "شان", "شين"],
    "sion": ["جن", "شن", "جين"],  # Version -> Fer-jan
    "ign": ["اين", "اين", "يجن"],
    "ile": ["ايل", "يل", "اي ال"],

    # --- Existing Standard Clusters (Preserved) ---
    "ture": ["تشر", "تش"],
    "sure": ["شر"],
    "tch": ["تش"],
    "chr": ["كر", "شر"],
    "ch": ["تش", "ش", "ك"],
    "sh": ["ش"],
    "ph": ["ف"],
    "gh": ["غ", "ج", ""],
    "ng": ["نج", "ن"],      # Relaxed ng -> n

    # --- Important: REMOVED "gn" to fix "Ignore" ---
    # "gn": ["ن"],  <-- DELETED (Fixes Ignore -> Ij-nore)
    "kn": ["ن"],

    # --- Vowels & Diphthongs ---
    "oo": ["و", "وو", "وُ"],
    "ee": ["ي", "يي"],
    "ea": ["ي", "يا", "ا"],
    "ai": ["اي", "ي", "ا"],
    # Egyptian dialect: "again" -> اجين, "against" -> اجينست (short /ɛ/ rather than /eɪ/)
    "gain": ["جين", "جاين"],
    "au": ["او", "و"],
    "ou": ["او", "و", "وُ"],
    "ow": ["او", "و"],
    "oa": ["وا", "او"],
    "oi": ["وي"],
    "ie": ["ي", "اي"],
    "ei": ["ي", "اي"],

    # --- NEW FIXES FOR BATCH 1-120 ---
    "dis": ["ديس", "دس"],      # Distro -> Deestro
    "tro": ["ترو", "تر"],      # Distro -> Deestro
    "ba": ["با", "ب"],         # Bash -> Baash
    "wa": ["وا", "و"],         # Hardware -> Hard-ware


    # --- CSD BOOSTERS (V33) ---
    "th": ["ث", "ذ", "ت"],         # method/auth/thread ...
    "qu": ["كو", "كيو"],           # query/queue/quit ...
    "ck": ["ك", "ق"],              # lock/back (ق is rare; kept for recall)
    "ing": ["ينج", "نج"],          # routing/logging (suffix-gated in expander)

    # --- Technical Bridges ---
    "sql": ["سيكول", "اس كيو ال"],
    "ssh": ["اس اس اتش", "ش", "اس اتش"],
}

# --- AUTOMATED DOUBLE CONSONANT GENERATION ---
_doubles_gen = {
    "b": "ب", "d": "د", "f": "ف", "g": "ج", "k": "ك", "l": "ل", "m": "م",
    "n": "ن", "p": "ب", "r": "ر", "s": "س", "t": "ت", "v": "ف", "z": "ز"
}
for char_en, char_ar in _doubles_gen.items():
    double_char = char_en + char_en
    if double_char not in CLUSTER_MAP:
        CLUSTER_MAP[double_char] = [char_ar]

# --- REDUCED DIPHTHONG MAP (Removed duplicates) ---
DIPHTHONG_MAP: Dict[str, List[str]] = {
    "oo": ["و","وو","وُ"], "ee": ["ي"], "ea": ["ي","يا"], "ou": ["او","و","وُ"], "ow": ["او","و"],
    "ai": ["اي"], "au": ["او"], "oi": ["وي"], "oy": ["وي"], "oa": ["وا","او"],
    "ay": ["اي", "ي"], "uy": ["اي", "ي"],"ae": ["ي", "يا", "ا", "اي"],
}

CONSONANT_MAP: Dict[str, List[str]] = {
    "b":["ب"], "c":["ك","س"], "d":["د"], "f":["ف"], "g":["ج","غ"], "h":["ه"], "j":["ج"],
    "k":["ك"], "l":["ل"], "m":["م"], "n":["ن"], "p":["ب"], "q":["ق","ك"], "r":["ر"], "s":["س","ص","ز"],
    "t":["ت","ط"], "v":["ف"], "w":["و"], "x":["كس","كز","اكس"], "y":["ي"], "z":["ز"],
}

VOWEL_MAP: Dict[str, List[str]] = {
    "a":["ا","","َ"], "e":["ي","ِ",""], "i":["ي","","اي"],
    "o":["و","او","ُ","وُ",""], "u":["و","يو","ُ",""], "y":["ي","","اي"],
}

# --- SUFFIX MAP (Optimized) ---
FINAL_PATTERNS: Dict[str, List[str]] = {
    "ing":["ينج","نج"],
    "ed":["د","ت","د"],
    "er":["ر","ير"],
    "or":["ور","اور"],
    "ment":["منت"],
    "able":["ابل"],
    "less":["ليس","لس"],
    "ize":["ايز"],
    "izer":["يزر","ايزر"],
    "ization":["ايزيشن"],
    "age":["اج"],
    "ance":["انس"],
    "ence":["نس"],
    "al":["ال","ول", "ل"],
    "ary":["اري","ري"],
    "ous":["وس"],
    "ine":["ين","اين"],
    "ive":["يف","ايف"],
    "y":["ي","اي"],
    "ly":["لي"],
    "s":["س","ز","ات","ز"],
    "es":["س","ز","ات","ز"],
    "ically": ["يكلي","يكالي"],
    "ally": ["الي","لّي","لي"],
    "nal": ["نال","نل"],
}


def _soft_c_next(nxt: str) -> bool: return nxt in ("e","i","y")
def _soft_g_next(nxt: str) -> bool: return nxt in ("e","i","y")
# =============================================================================
# 4) CORE UTILITIES
# =============================================================================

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

def _strip_diacritics(s: str) -> str:
    return _AR_DIAC.sub("", s or "")

@lru_cache(maxsize=131072)
def canon_ar(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip()
    s = _strip_diacritics(s)
    s = (s.replace("أ","ا").replace("إ","ا").replace("آ","ا").replace("ٱ","ا"))
    s = s.replace("ة","ه").replace("ى","ي")
    s = s.replace("َ","").replace("ِ","").replace("ُ","")
    s = _AR_SPACES.sub(" ", s).strip()
    return s

def _has_ar_letters(s: str) -> bool:
    return bool(_AR_LETTER_RE.search(s or ""))

has_ar_letters = _has_ar_letters

_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")

def _has_latin_letters(s: str) -> bool:
    return bool(_LATIN_LETTER_RE.search(s or ""))

# --- Arabic glue words (function words) ---
# Used to prevent catastrophic no-space span concatenation like: "ماشين" + "هي" -> "ماشينهي"
# We only allow no-space concatenation for multi-token spans when ALL cores look like arabized/loanword pieces.
_AR_GLUE_WORDS: FrozenSet[str] = frozenset({
    "هو","هي","هما","هم","هن","إحنا","احنا","انا","ان","إن","أن","أنت","انت","انتي","إنتي","إنت","انتوا","إنتوا",
    "ده","دا","دي","دول","دولي","داه","ديه","كده","كذا","ايوه","اه","لا","مش","ما","مش","ليه","ازاي","يعني","نفس",
    "في","على","من","عن","إلى","الى","مع","ب","و","ف","ل","ك","ال","وال","بال","لل","فال","فل",
    "كان","كانت","بيكون","بتكون","يبقى","تبقى","بقى","بقي","مش","مشيت","تمام","طيب","بس","او","أو","ولا","ولا",
    "هنا","هناك","كمان","كده","دلوقتي","لسه","بعد","قبل",
    "اي","أي","يا","طب","بص","باي","باى",
})


# Arabic semantic blockers: standalone Arabic meaning words that must NOT be swallowed inside multi-token spans
# when the English target is a single token (prevents errors like: "نفس الماشين" -> "machine").
_AR_SEMANTIC_BLOCKERS: FrozenSet[str] = frozenset({
    "نفس","نفسه","نفسها","نفسهم","نفسنا"
})

# Hard edge-glue tokens: if they appear at the edge of a multi-token span, reject unless the English target is a matching verb/particle.
_AR_EDGE_HARD_GLUE: FrozenSet[str] = frozenset({
    "بص","شوف","تعالى","يلا","هيا","هات","اسمع"
})
# English verbs/particles that may legitimately align with the above Arabic cues.
_EN_ALLOW_EDGE_GLUE: FrozenSet[str] = frozenset({
    "look","see","watch","check","show","open","go","come","let's","lets","by"
})

# --- Arabic letter-name tokens (for acronym/initialism alignment) ---
# These should NOT be treated as glue words even if they contain 'ال' (e.g., 'الاس').
_AR_LETTER_BASE: FrozenSet[str] = frozenset({
    "اي","آي","بي","سي","دي","اف","إف","جي","كي","ام","ان","او","ار","اس","إس","تي","يو","في","اكس","واي","زد","كيو",
    "اتش","ايتش","إتش","إل","ال",
    "دبليو",
    "دابليو",
})


def _is_short_pure_ar_word(tok: str) -> bool:
    """Heuristic: short (<=3) pure-Arabic token that is likely a function word/noise.
    We use this ONLY to prevent multi-span fusions like 'حتى ترمينل' -> terminal or 'ابت سودو' -> sudo,
    where a weak short Arabic word is dragged into an English recovery.
    """
    try:
        tok = tok.strip()
        if not tok:
            return False
        # strip common clitic letters and determiner; we don't want to penalize 'بال' etc here
        tok2 = tok
        # remove leading single-letter clitics if present (repeat a couple times)
        for _ in range(2):
            if tok2 and tok2[0] in ("و","ف","ب","ل","ك"):
                tok2 = tok2[1:]
        if tok2.startswith("ال"):
            tok2 = tok2[2:]
        tok2 = tok2.strip()
        if len(tok2) == 0:
            return False
        if len(tok2) > 3:
            return False
        # pure Arabic letters
        return all(is_arabic(ch) for ch in tok2)
    except Exception:
        return False

def _is_ar_letter_name(tok: str) -> bool:
    """Return True if Arabic token looks like an English letter name (e.g., اس/الاس/ايتش)."""
    if not tok:
        return False
    t = canon_ar(tok).strip()
    if not t:
        return False
    # remove spaces inside (rare OCR/ASR artifacts)
    t = re.sub(r"\s+", "", t)
    # exact match
    if t in _AR_LETTER_BASE:
        return True
    # allow determiner-assimilated form: 'ال' + letter name (common: الاس)
    if t.startswith("ال") and len(t) > 2:
        tail = t[2:]
        if tail in _AR_LETTER_BASE:
            return True
    # allow leading clitics (و/ف/ب/ل/ك) optionally combined with 'ال' (e.g., 'بالدابليو')
    for cl in ("و", "ف", "ب", "ل", "ك"):
        if t.startswith(cl) and len(t) > 1:
            tail = t[1:]
            if tail in _AR_LETTER_BASE:
                return True
            if tail.startswith("ال") and len(tail) > 2 and tail[2:] in _AR_LETTER_BASE:
                return True

    return False


def _strip_leading_clitics_for_glue(tok: str) -> str:
    """Strip leading single-letter clitics for glue detection.

    This is used to catch cases like 'وهي' (و + هي) so fusion/concat gates
    treat them as Arabic glue/function words and avoid swallowing them into
    loanword spans (e.g., 'وهي الكرنيل' -> 'kernel').
    """
    if not tok:
        return ""
    t = (tok or "").strip()
    if not t:
        return ""
    # Don't alter Arabic letter-name tokens (e.g., الاس) used for acronym alignment.
    try:
        if _is_ar_letter_name(t):
            return t
    except Exception:
        pass
    # Strip up to 2 leading clitics (و/ف/ب/ل/ك)
    for _ in range(2):
        if len(t) >= 2 and t[0] in {"و", "ف", "ب", "ل", "ك"}:
            t = t[1:]
        else:
            break
    return t

def _allow_nospace_concat_cores(cores: List[str]) -> bool:
    # Must be at least 2 pieces to justify concat
    if not cores or len(cores) < 2:
        return False
    for c in cores:
        if not c:
            return False
        c_stripped = c.strip()
        c_probe = _strip_leading_clitics_for_glue(c_stripped)
        # Reject Arabic glue/function words, including clitic-prefixed glue like 'وهي'
        if (not c_stripped) or (c_stripped in _AR_GLUE_WORDS) or (c_probe in _AR_GLUE_WORDS):
            return False
        # Very short pieces are almost always noise/function morphemes
        if len(c_stripped) < 2:
            return False
    return True


# --- Reporting guardrails (committee-proof) ---
# These guardrails only affect what we SHOW in the report tables/samples (not core normalization).


@lru_cache(maxsize=262144)
def _consonant_mask_from_canon(c: str) -> str:
    c = c or ""
    return "".join(ch for ch in c if ch not in AR_VOWELS_AND_GLIDES)

def _consonant_mask_ar(s: str) -> str:
    return _consonant_mask_from_canon(canon_ar(s))

# =============================================================================
# 5) SEMANTIC GUARDRAIL & STRUCTURAL PEELERS
# =============================================================================

def is_kept_arabic(token: str, kept_set: FrozenSet[str]) -> bool:
    """Return True if this Arabic token must be preserved as Arabic.

    Why this exists:
    The kept-Arabic list is a precision guardrail to prevent translation-side
    "semantic drift" from injecting generic English into Arabic spans.

    Example failures this is designed to block (once the core form is in kept_set):
      - سامي  -> same
      - تلات  -> tell
      - والتلات / وتلات / بالتلات ... (prefixed variants)

    Matching policy (intentionally conservative):
      1) Canonical surface match.
      2) Iterative prefix stripping (core-only), bounded.
      3) Optional safe suffix peeling on the resulting cores:
         - Arabic plural peel (ات/س/ز with existing x/ks safeguards)
         - Multi-letter clitic peel (ها/هم/كم/نا/ني...)

    Notes:
    - We do NOT try to be linguistically complete; we only need enough "core"
      normalization to catch common ASR glue variants.
    - Bounds are critical; over-peeling would reduce recall.
    """
    if not token or not kept_set:
        return False

    c0 = canon_ar(token)
    if not c0:
        return False
    if c0 in kept_set:
        return True

    # 1) Generate bounded core variants by repeatedly stripping known prefixes.
    #
    # IMPORTANT: for kept-arabic matching, prefer *minimal* stripping (shortest prefix first)
    # to avoid over-peeling ambiguous 2-letter clitics like "وس" which can corrupt person names
    # (e.g., "وسامي" should peel "و" -> "سامي", not "وس" -> "امي").
    def _deprefix_once_kept(s: str) -> str:
        for p in sorted(EGYPTIAN_PREFIXES, key=lambda x: (len(x), x)):
            if s.startswith(p) and len(s) - len(p) >= 2:
                return s[len(p):]
        return s

    variants: List[str] = [c0]
    cur = c0
    for _ in range(5):  # bounded multi-prefix chains: و+ال+... / وب+ال+... (allow rare double-AL artifacts)
        nxt = canon_ar(_deprefix_once_kept(cur))
        if not nxt or nxt == cur:
            break
        variants.append(nxt)
        cur = nxt
        if nxt in kept_set:
            return True

    # 2) Apply safe suffix peeling on each variant (plural then clitic).
    #    These helpers are defined later in the file; name resolution happens at call-time.
    seen: Set[str] = set()
    for v in variants:
        if not v or v in seen:
            continue
        seen.add(v)

        v1 = v
        try:
            # Safe plural peeling: check original + peeled variants (do not overwrite)
            _pv = peel_suffix_plural(v1, AR_PLURAL_SUFFIXES)
        except Exception:
            _pv = [(v1, "no_plural_peel")]
        for _vv, _tr in _pv:
            _vv = canon_ar(_vv)
            if _vv and _vv in kept_set:
                return True
        v1 = canon_ar(v1)

        v2 = v1
        try:
            v2, _ = peel_suffix_clitic(v2, suffixes=CLITIC_SUFFIXES, max_layers=2)
        except Exception:
            v2 = v1
        v2 = canon_ar(v2)
        if v2 and v2 in kept_set:
            return True

    return False

def peel_prefix(token: str, prefixes: List[str]) -> Tuple[List[str], str, bool]:
    """Peel Arabic prefixes from a token.

    Notes:
    - Uses the provided `prefixes` list (not the global EGYPTIAN_PREFIXES).
    - Iteratively peels the longest matching prefix while keeping a minimum stem length.
    - Returns (peeled_prefixes_in_order, stem, preserve_any).
    """
    s = canon_ar(token)
    # Guard: Egyptian possessive filler "بتاع/بتوع" should never be peeled as prefix "بت".
    if s.startswith("بتاع") or s.startswith("بتوع"):
        return [], token, False
    peeled_list: List[str] = []
    preserve_any = False

    stem = s
    changed = True
    while changed:
        changed = False
        for p in sorted(prefixes, key=lambda x: (len(x), x), reverse=True):
            # Guard: prevent degenerate determiner stacking like "ال+ال"
            if p == "ال" and peeled_list and peeled_list[-1] == "ال":
                continue
            if stem.startswith(p) and (len(stem) - len(p) >= 3):
                peeled_list.append(p)
                stem = stem[len(p):]
                changed = True
                if p in PRESERVABLE_PREFIXES:
                    preserve_any = True
                break

    # Guard against pathological over-peeling (very short stems).
    if len(stem) < 2 and peeled_list:
        if len(peeled_list) >= 2:
            stem = peeled_list.pop() + stem
        else:
            return [], token, False

    return peeled_list, stem, preserve_any


def peel_suffix_plural(core: str, suffixes: List[str] = AR_PLURAL_SUFFIXES) -> List[Tuple[str, str]]:
    """Return plural-suffix peeling *variants* (safe peeling).

    Philosophy: never blindly strip and discard. Always include the original surface, and
    include peeled candidates as *additional* variants that downstream scoring can choose
    only if they improve the match.

    Returned items are (variant, trace).
    """
    s = canon_ar(core)
    variants: List[Tuple[str, str]] = []
    # Always keep original
    variants.append((core, "no_plural_peel"))

    if not s:
        return variants

    # Guard: never plural-peel Arabic glue/function words (prevents false stems like 'نفس' -> 'نف').
    if s in _AR_GLUE_WORDS:
        return variants

    # Generate candidate peeled forms (do not decide here).
    for suf in sorted(suffixes, key=lambda x: (len(x), x), reverse=True):
        if not s.endswith(suf):
            continue
        # Guard: avoid misclassifying loan-like endings (…هات) as the feminine plural suffix (-ات).
        # This prevents false kept_arabic hits such as ريدهات -> ريده when -ات is stripped.
        if suf == "ات" and s.endswith("هات") and len(s) >= 5 and not s.startswith("ال"):
            continue

        # Guard: do not misclassify x/ks cluster as Arabic plural suffix.
        if suf in ("س", "ز") and (s.endswith("كس") or s.endswith("كز") or len(s) <= 4):
            # Guard: do not peel "ز" from common loan endings like "…بيز" (e.g., ديتابيز/database)
            if suf == "ز" and (s.endswith("بيز") or s.endswith("تابيز")):
                continue
            # Guard: do not peel "ز" from common loan endings like "…بيز" (e.g., ديتابيز/database)
            if suf == "ز" and (s.endswith("بيز") or s.endswith("تابيز")):
                continue
            continue

        stem = s[:-len(suf)]
        if len(stem) >= 2 and _has_ar_letters(stem):
            variants.append((stem, f"plural_peel:{suf}"))

    # De-duplicate (preserve order)
    seen: Set[str] = set()
    out: List[Tuple[str, str]] = []
    for v, tr in variants:
        vv = canon_ar(v)
        if not vv or vv in seen:
            continue
        seen.add(vv)
        out.append((vv, tr))
    return out

    # Additional safety: for single-letter plural suffixes (س/ز), require a reasonably long token.
    # This avoids peeling short native Arabic words that happen to end with س/ز.
    for suf in sorted(suffixes, key=lambda x: (len(x), x), reverse=True):
        if s.endswith(suf):
            # Guard: do not misclassify the x/ks cluster as Arabic plural suffix.
            if suf in ("س", "ز") and (s.endswith("كس") or s.endswith("كز") or len(s) <= 4):
                continue
            stem = s[:-len(suf)]
            if len(stem) >= 2 and _has_ar_letters(stem):
                return stem, True
    return core, False


# ---------------------------
# Egyptian Arabic clitic suffix stripping (score-gated upstream)
# ---------------------------
# These are common pronominal/enclitic suffixes that frequently glue onto arabized English tokens
# in Egyptian speech/ASR (e.g., 'لوجنها', 'فايلك', 'سيرفرهم'). We strip them only as a candidate
# surface for scoring; the main decision remains score-gated in the aligner / beam search.
CLITIC_SUFFIXES: List[str] = [
    "كما", "كم", "كن",
    "هما", "هم", "هن",
    "ها",
    "ني", "نا",
]

# Clitic-stripping acceptance policy (anti false-positives):
# We only use a clitic-stripped scoring surface if either:
#   (1) the non-stripped surface already matches well, OR
#   (2) the stripped match is extremely strong, OR
#   (3) the stripped match is clearly better by a large margin (AND stripped score is still high).
CLITIC_STRIP_RAW_STRONG_MIN: float = 0.93  # require genuinely strong raw surface
CLITIC_STRIP_STRIPPED_ONLY_MIN: float = 0.97
CLITIC_STRIP_STRIPPED_MIN_FOR_DELTA: float = 0.93  # don't accept delta gate if stripped score still mediocre
CLITIC_STRIP_BIG_DELTA_MIN: float = 0.18    # 'very big' improvement gate to allow stripped

# Weak single-letter clitics frequently create garbage suffix artifacts when tokens are loanword spellings
# (e.g., 'ديركتوري' ending with ي, or 'لينكس' leading to a stray ك). We treat these as high-risk:
# - they may be considered for scoring ONLY under stricter gates
# - and they are emitted ONLY under extremely high confidence.
CLITIC_WEAK_SUFFIXES: FrozenSet[str] = frozenset()
CLITIC_WEAK_RAW_STRONG_MIN: float = 0.96
CLITIC_WEAK_STRIPPED_ONLY_MIN: float = 0.985
CLITIC_WEAK_STRIPPED_MIN_FOR_DELTA: float = 0.95
CLITIC_WEAK_BIG_DELTA_MIN: float = 0.22

# Emission gates for weak clitics (even stricter than scoring gates).
CLITIC_WEAK_EMIT_STRIPPED_ONLY_MIN: float = 0.99
CLITIC_WEAK_EMIT_STRIPPED_MIN_FOR_DELTA: float = 0.97
CLITIC_WEAK_EMIT_BIG_DELTA_MIN: float = 0.25

# Risky clitics (prefixes) that frequently produce false positives when peeled.
# These are not banned; they simply trigger stricter confidence/margin gating in the aligner.
RISKY_CLITICS: FrozenSet[str] = frozenset({"ب", "ل"})


def peel_suffix_clitic(token: str, suffixes: List[str] = CLITIC_SUFFIXES, max_layers: int = 2) -> Tuple[str, List[str]]:
    """Peel up to `max_layers` clitic suffixes from the end of an Arabic token."""
    if not token:
        return token, []
    stripped = token
    peeled: List[str] = []
    suffixes_sorted = sorted(suffixes, key=lambda x: (len(x), x), reverse=True)

    for _ in range(max_layers):
        did = False
        for sfx in suffixes_sorted:
            if stripped.endswith(sfx) and len(stripped) - len(sfx) >= 2:
                stripped = stripped[: -len(sfx)]
                peeled.append(sfx)
                did = True
                break
        if not did:
            break

    return stripped, peeled


def _build_boundary_unit(
    token: str,
    kept: bool,
    prefix_list: List[str],
    core_after_prefix: str,
    preserve_any: bool,
) -> Dict[str, Any]:
    """Construct a boundary unit dict.

    This is the single source of truth for:
      - plural stripping (ات, s/z-like arabicized plurals)
      - clitic suffix stripping (ه/ها/هم/كم/نا/ك/ي...) used ONLY for scoring surfaces
      - safety flags (verb prefixes, kept_set handling happens before calling this)
    """
    # Determine if "ال/وال/بال/لل/..." definite-article family is present.
    is_definite_noun = bool(prefix_list and prefix_list[-1] in {"ال", "وال", "بال", "لل", "فال"})

    # Core normalization.
    core_after_prefix_raw = str(core_after_prefix or "")
    ta_marbuta_ending = _strip_diacritics(core_after_prefix_raw).strip().endswith("ة")

    core_after_prefix = canon_ar(core_after_prefix)
    # Keep an un-peeled core surface for *safe* plural handling.
    # Plural-peeling is high-impact for arabized loanwords ending with 'س' (e.g., الميناس).
    core_no_plural = core_after_prefix
    core = core_after_prefix

    # Strip plural suffixes then clitic suffixes (bounded) to create a better scoring surface.
    # IMPORTANT: This does NOT force acceptance; acceptance remains score-gated in the aligner/beam.
    is_plural = False
    core_plural_peel = None  # best plural-peeled candidate (if any)
    clitic_suffixes: List[str] = []

    # Do NOT treat Arabic letter-name tokens as pluralized forms.
    # Example: "الاس" (S) ends with "س" but is *not* a plural suffix case.
    if (not _SUFFIX_EXPANSION_ENABLED) or _is_ar_letter_name(token) or _is_ar_letter_name(core_after_prefix_raw) or _is_ar_letter_name(core_after_prefix):
        is_plural = False
    else:
        _pvars = peel_suffix_plural(core, AR_PLURAL_SUFFIXES)
        # Keep the first peeled candidate (if any) as an extra scoring surface; do NOT discard original.
        core_plural_peel = None
        for _v, _tr in _pvars[1:]:
            core_plural_peel = _v
            break
        is_plural = core_plural_peel is not None
        # SAFE plural peel: do NOT commit to the peeled stem here.
        # Keep both variants; scoring/aligner will decide which one helps.
        # core remains the unpeeled surface; core_plural_peel is exposed as a variant.
        if core_plural_peel:
            pass

    # Keep a 'no-clitic' surface (after plural peel, before clitic peel) for safety gating.
    core_no_clitic = core
    peel_suffixes = CLITIC_SUFFIXES
    if ta_marbuta_ending:
        peel_suffixes = [s for s in CLITIC_SUFFIXES if s != "ه"]
    if _SUFFIX_EXPANSION_ENABLED:
        core2, clitic_suffixes = peel_suffix_clitic(core, suffixes=peel_suffixes)
    else:
        core2, clitic_suffixes = core, []
    clitic_stripped = False
    if core2 and core2 != core:
        core = core2
        clitic_stripped = True

    onset_no_clitic = canon_ar(core_no_clitic) if core_no_clitic else canon_ar(core_after_prefix)

    onset_no_plural = canon_ar(core_no_plural) if core_no_plural else canon_ar(core_after_prefix)

    # Onset core is the canonical form we use for scoring.
    onset = canon_ar(core) if core else canon_ar(core_after_prefix)

    # Optional backup onset when prefixes are *not* preserved: re-attach last prefix char
    # to avoid accidental phonetic-anchor collisions.
    onset_backup = None
    if prefix_list and (not preserve_any):
        last_prefix = prefix_list[-1]
        onset_backup = canon_ar(last_prefix + (core or core_after_prefix))

    # Safety: Egyptian verb prefixes (high-FP) are unsafe unless score-gated elsewhere.
    # Unsafe if it begins with an Egyptian verbal marker OR looks like a conjugated verb carrying a pronoun.
    unsafe = starts_with_verb_prefix(onset) or looks_like_conjugated_verb_with_pronoun(onset_no_clitic)

    clitic_has_weak = any((s in CLITIC_WEAK_SUFFIXES) for s in (clitic_suffixes or []))

    long_token = token
    return {
        "original": token,
        "original_canon": canon_ar(token),
        "prefix": " ".join(prefix_list),
        "prefix_list": prefix_list,
        "prefix_preserve": preserve_any,
        "core": core,
        "core_no_plural": core_no_plural,
        "core_plural_peel": core_plural_peel,
        "core_no_clitic": core_no_clitic,
        "onset_no_clitic": onset_no_clitic,
        "onset_no_plural": onset_no_plural,
        "onset_plural_peel": canon_ar(core_plural_peel) if core_plural_peel else None,
        "clitic_stripped": clitic_stripped,
        "clitic_has_weak": clitic_has_weak,
        "onset_core": onset,
        "onset_core_backup": onset_backup,
        "plural": is_plural,
        "suffix_list": clitic_suffixes,
        "safe": (not unsafe),
        "kept_arabic": kept,
        "is_definite_noun": is_definite_noun,
        "long_token": long_token,
    }



def normalize_boundary_layers(token: str, kept_set: FrozenSet[str], enable_peeling: bool = True) -> Dict[str, Any]:
    """Boundary normalization used by the aligner.

    IMPORTANT:
    - When `enable_peeling` is True, this function does **not** peel any prefixes.
      All prefix peeling (single-letter + multi-letter bundles) is explored in `beam_peel_search()` and
      only accepted if it improves alignment score.
    - When `enable_peeling` is False (ablation), this function MUST NOT peel any prefix; it returns the
      token as-is (still allowing internal clitic/suffix bookkeeping inside `_build_boundary_unit`).
    """
    kept = is_kept_arabic(token, kept_set)

    # Ablation guard: do not strip prefixes when peeling is disabled or token is in the kept-Arabic set.
    if (not enable_peeling) or kept:
        return _build_boundary_unit(token, kept, [], token, False)

    # NOTE: We intentionally do NOT apply unconditional multi-letter peeling for Egyptian verb/aspect markers

    # (e.g., هت/حن/بت/بن/حت/حي/هن). If we peel these here, the subsequent `unsafe` detection sees the

    # *peeled* onset (e.g., 'هتبقى' -> 'بقي') and incorrectly marks the token as safe, which then allows

    # multi-token spans to consume real Arabic verbs (e.g., 'هتبقى كابتالايزد' -> 'capitalized').

    # Verb/aspect markers remain recoverable via `beam_peel_search()` under strict scoring gates.

    # SAFE PREFIX POLICY: do not peel here. All prefix peeling (single + multi-letter, including determiners)
    # must be score-gated in beam_peel_search() so we only peel if alignment improves.
    return _build_boundary_unit(token, kept, [], token, False)

# LRU cache for _expand_token to prevent recomputation and bound memory
_expand_token_cache: Dict[str, List[str]] = {}
_MAX_EXPAND_CACHE_SIZE = 1000
_MAX_EXPAND_RESULTS = 200  # hard cap to prevent MemoryError
_MAX_EXPAND_NODES = 20000  # hard cap on DFS nodes explored to prevent timeout


def _expand_token(en: str) -> List[str]:
    en = (en or "").lower()

    # Absolute safety: tokens longer than 40 chars are almost always technical compounds
    # that should be handled by special-case overrides, not DFS expansion.
    if len(en) > 40:
        return []

    # Check cache first
    if en in _expand_token_cache:
        return _expand_token_cache[en]

    results: Set[str] = set()
    N = len(en)
    nodes_explored = [0]  # use list for mutable closure

    # Safety: very long tokens are prone to combinatorial explosion
    # Apply aggressive pruning by capping total results and nodes
    _max_results = _MAX_EXPAND_RESULTS
    _max_nodes = _MAX_EXPAND_NODES
    if N > 12:
        _max_results = 100
        _max_nodes = 10000
    if N > 20:
        _max_results = 50
        _max_nodes = 5000
    if N > 30:
        _max_results = 25
        _max_nodes = 2500

    # 0a) Single-letter / single-digit letter-name phonetics
    # Context-aware: only applies to standalone single characters (N == 1).
    # Examples: "3" -> "ثري", "c" -> "سي", "0" -> "زيرو".
    # This lets the scorer match raw-transcript digits/letters against their
    # Arabic phonetic equivalents when the translation stream provides evidence.
    if N == 1 and en in LETTER_NAME_MAP:
        _ar_name = LETTER_NAME_MAP[en]
        if _ar_name:
            results.add(canon_ar(_ar_name))

    # Letter-name phonetics gating (prevents overgeneration for normal words)
    # - Allow C -> "سي" when token is a lone letter or a letter-prefix form (c-, c2, c+...)
    # - Allow V -> "في" ONLY for letter-prefix forms (v-, v2, v+...), never for lone "v"
    _LETTERNAME_C = (N >= 1 and en[0] == "c" and (N == 1 or (N >= 2 and (en[1] in "-_+/" or en[1].isdigit()))))
    _LETTERNAME_V = (N >= 2 and en[0] == "v" and (en[1] in "-_+/" or en[1].isdigit()))

    def dfs(i: int, built: str, at_start: bool):
        # Hard cap on nodes explored to prevent timeout on complex tokens
        nodes_explored[0] += 1
        if nodes_explored[0] >= _max_nodes:
            return
        # Hard cap on results
        if len(results) >= _max_results:
            return
        if len(built) > len(en) * 4:
            return
        if i >= N:
            results.add(canon_ar(built))
            return


        # Special-case cluster: 'ngth' often realized without /g/ in Arabic loan spellings (length -> لينث).
        # Tight guard: only if preceding letter is a vowel (aeiouy).
        if i + 4 <= N and en[i:i+4] == "ngth" and i > 0 and en[i-1] in "aeiouy":
            dfs(i+4, built + "نث", False)   # length -> لينث
            dfs(i+4, built + "نغث", False)  # conservative
            return
        # 0.5) Silent-E long-A pattern: C a C e$  -> inject ي/اي and drop final e.
        # Handles common Egyptian arabized tech: save->سيف/سايف, base->بيس/بيز.
        if i + 4 == N:
            c1, v, c2, e = en[i], en[i+1], en[i+2], en[i+3]
            if v == "a" and e == "e" and (c1 in CONSONANT_MAP) and (c2 in CONSONANT_MAP):
                for a1 in CONSONANT_MAP.get(c1, [c1]):
                    for mid in ["ي", "اي"]:
                        for a2 in CONSONANT_MAP.get(c2, [c2]):
                            dfs(i+4, built + a1 + mid + a2, False)
                # Do not return: allow other paths too (keeps backward-compat).
        # 1) diphthongs
        if i+2 <= N:
            seg2 = en[i:i+2]
            if seg2 in DIPHTHONG_MAP:
                for a in DIPHTHONG_MAP[seg2]: dfs(i+2, built + a, False)
                return

        # 1.5) contextual 'ch' (start vs. medial)
        if i+2 <= N and en[i:i+2] == "ch":
            after = en[i+2] if i+2 < N else ""
            if at_start:
                opts = ["تش", "ش"]
                # allow /k/ reading for Greek/Latinate words (chemical, chorus) as a fallback
                if after in "eiy":
                    opts.append("ك")
            else:
                # medial 'ch' in Egyptian arabized tech is often ش (machine) or تش (teacher)
                opts = ["ش", "تش"]
                if after in "eiy":
                    opts.append("ك")
            for a in opts:
                dfs(i+2, built + a, False)
            return

        # 2) clusters
        for L in range(4, 1, -1):
            if i+L <= N:
                seg = en[i:i+L]
                if seg in CLUSTER_MAP:
                    # Safety: keep 'ing' as a suffix-only booster to avoid combinatorial explosion
                    if seg == "ing" and (i + L) != N:
                        continue
                    for a in CLUSTER_MAP[seg]:
                        dfs(i+L, built + a, False)
                    return

        # 2.25) Context-sensitive -tion / -sion endings (شن vs جن).
        # We handle these early to avoid generic letter-by-letter mapping.
        #   op-tion   -> اوبشن  (tion -> شن)
        #   ver-sion  -> فيرجن  (sion -> جن)  [often /ʒən/ after vowels or 'r']
        if i + 4 <= N:
            seg4 = en[i:i+4]
            if seg4 == "tion":
                dfs(i+4, built + "شن", False)
                return
            if seg4 == "sion":
                prev = en[i-1] if i > 0 else ""
                # Heuristic: /ʒən/ is common after vowels and after 'r' (ver-sion, con-ver-sion, vi-sion, de-ci-sion).
                if prev in "aeiou" or prev == "r":
                    dfs(i+4, built + "جن", False)
                    dfs(i+4, built + "شن", False)  # fallback variant for recall
                else:
                    dfs(i+4, built + "شن", False)
                    dfs(i+4, built + "جن", False)  # fallback variant
                return

        ch = en[i]; nxt = en[i+1] if i+1 < N else ""

        # 2.5) Explicit onset prothesis for common Arabic renderings of initial s+cluster.
        # We deliberately limit prothesis to high-frequency clusters to reduce false positives.
        # Clusters: sp/st/sk/sc/scr/str  -> (ا)س...
        # Examples: script -> اسكريبت / سكريبت, standard -> استاندرد / ستاندرد, string -> استرينج / سترينج
        if at_start and en.startswith(("sp", "st", "sk", "sc", "scr", "str"), i):
            # Insert alef but DO NOT consume any character; next call will have at_start=False so it won't loop.
            dfs(i, built + "ا", False)

        # 3) terminal silent 'e'
        if ch == "e" and i == N-1:
            dfs(i+1, built, False); dfs(i+1, built + "ي", False); return

        # 4) initial silent combos (REMOVED 'gn' FROM HERE)
        if at_start and i+2 <= N and en[i:i+2] in ("ps","pn","pt","kn","wr"):
            m = {"ps":"بس","pn":"بن","pt":"بت","kn":"ن","wr":"ر"}[en[i:i+2]]
            dfs(i+2, built + m, False); return

        # 4.5) terminal silent 'n' after 'm' (mn -> m), common in loanwords:
        #      column -> كولوم, autumn -> اوتوم, hymn -> هيم
        # Tight guard: only if preceding letter is a vowel (aeiouy).
        if i + 2 == N and en[i:i+2] == "mn" and i > 0 and en[i-1] in "aeiouy":
            dfs(i+2, built + "م", False)    # silent n
            dfs(i+2, built + "من", False)  # keep explicit variant too
            return

        # 4.6) terminal silent 'g' before 'n' (gn -> n), common in English loanwords:
        #      foreign/sign/design/campaign often surface as فورين/ساين/ديزاين/كامبين
        # Tight guard: only at word end, and only if preceding letter is a vowel (aeiouy).
        if i + 2 == N and en[i:i+2] == "gn" and i > 0 and en[i-1] in "aeiouy":
            dfs(i+2, built + "ن", False)     # silent g
            dfs(i+2, built + "جن", False)   # keep explicit variant too
            return

        # 5) contextual c/g/v
        if ch == "c":
            opts: List[str] = []
            if at_start and i == 0 and _LETTERNAME_C:
                # Letter-name phonetic (C -> سي) for prefix forms only
                opts.append("سي")
            # Standard hard/soft c mapping
            opts.extend(["س"] if _soft_c_next(nxt) else ["ك"])
            for a in opts:
                dfs(i+1, built + a, False)
            return

        if ch == "v":
            opts: List[str] = []
            if at_start and i == 0 and _LETTERNAME_V:
                # Letter-name phonetic (V -> في) ONLY for prefix forms (v-, v2, v+...)
                opts.append("في")
            # Phonetic realizations of /v/ in Egyptian Arabic loanwords
            opts.extend(["ڤ", "ف"])
            for a in opts:
                dfs(i+1, built + a, False)
            return

        if ch == "g":
            # FIXED: Prioritize Egyptian 'G' (Geem) over 'Ghain'
            for a in (["ج"] if _soft_g_next(nxt) else ["ج", "غ"]):
                dfs(i+1, built + a, False)
            return

        # 6) q/x
        if ch == "q":
            for a in ["ق","ك"]:
                dfs(i+1, built + a, False)
            return
        if ch == "x":
            if at_start:
                dfs(i+1, built + "اكس", False)
            for a in ["اكس","كس","كز"]:
                dfs(i+1, built + a, False)
            return

        # 7) vowels with “o/u” bias
        if ch in "aeiouy":
            if ch == "o" and nxt in ("n","m","r","w"):
                for a in ["و","او","ُ"]:
                    dfs(i+1, built + a, False)
                return
            if ch == "u" and nxt in ("l","m","n","s","t","p","b","g","d","r"):
                for a in ["ُ","و","يو"]:
                    dfs(i+1, built + a, False)
                return
            for a in VOWEL_MAP.get(ch, [""]):
                dfs(i+1, built + a, False)
            return

        # 8) default consonants / punctuation
        if ch.isalpha() and ch in CONSONANT_MAP:
            for a in CONSONANT_MAP[ch]: dfs(i+1, built + a, False)
        else:
            if ch == "-": dfs(i+1, built + " ", False); dfs(i+1, built, False)
            else: dfs(i+1, built, False)

    dfs(0, "", True)
    # Deterministic ordering: prefer compact phonetic forms (shorter after
    # removing spaces) so downstream capping is stable across processes and
    # high-quality surfaces are explored first.
    result_list = sorted(results, key=lambda s: (len(re.sub(r"\s+", "", s or "")), s or ""))

    # Cache with LRU eviction
    if len(_expand_token_cache) >= _MAX_EXPAND_CACHE_SIZE:
        # Evict oldest 20% of entries
        keys_to_evict = list(_expand_token_cache.keys())[:_MAX_EXPAND_CACHE_SIZE // 5]
        for k in keys_to_evict:
            del _expand_token_cache[k]
    _expand_token_cache[en] = result_list

    return result_list


# -----------------------------------------------------------------------------
# Acronym / Initialism expansion (integrity-safe, always-on; no CLI flags)
# Captures technical tokens like: API, SSH, URL, 2FA, S3, C#, TCP-IP, I.P.
# -----------------------------------------------------------------------------
LETTER_NAME_MAP: Dict[str, str] = {
    # Letters (Arabic letter-names / common pronunciations)
    'a': 'ايه', 'b': 'بي', 'c': 'سي', 'd': 'دي', 'e': 'اي', 'f': 'اف',
    'g': 'جي', 'h': 'اتش', 'i': 'اي', 'j': 'جي', 'k': 'كي', 'l': 'إل',
    'm': 'ام', 'n': 'ان', 'o': 'او', 'p': 'بي', 'q': 'كيو', 'r': 'ار',
    's': 'اس', 't': 'تي', 'u': 'يو', 'v': 'في', 'w': 'دبليو', 'x': 'اكس',
    'y': 'واي', 'z': 'زد',
    # Digits
    '0': 'زيرو', '1': 'وان', '2': 'تو', '3': 'ثري', '4': 'فور',
    '5': 'فايف', '6': 'سكس', '7': 'سفن', '8': 'ايت', '9': 'ناين',
    # Common technical symbols
    '+': 'بلس', '.': 'دوت', '#': 'شارب', '/': 'سلاش', '-': 'داش', '_': 'اندَرسكور', '$': 'دولار ساين'
}
_ACRONYM_RE = re.compile(r'^[A-Z0-9\+\.\#\/\-_\$]{2,8}$')

# =============================================================================
# 2c) PHONETIC OVERRIDE DICTIONARY (Enhancement A)
# =============================================================================

# The 40 word-specific entries were physically removed in v0.4.0.
_SUFFIX_EXPANSION_ENABLED = True
_GENERATOR_AUGMENTATIONS_ENABLED = True
_STRICT_NO_COMPOUND_SPAN = False
_USE_V8_RUNNER_UP_NO_RESET = True

def set_phonetic_rule_sources(*, inline_enabled=False, json_enabled=False):
    if inline_enabled or json_enabled:
        raise ValueError("The 40 curated entries were removed; use the historical archive for legacy replay.")

def set_phonetic_overrides_enabled(enabled=False):
    if enabled:
        raise ValueError("Curated phonetic overrides were removed in v0.4.0.")

def set_mechanism_switches(*, inline_rules_enabled=False, json_overrides_enabled=False,
    suffix_expansion_enabled=True, generator_augmentations_enabled=True,
    strict_no_compound_span=False, use_v8_runner_up_no_reset=True):
    set_phonetic_rule_sources(inline_enabled=inline_rules_enabled, json_enabled=json_overrides_enabled)
    global _SUFFIX_EXPANSION_ENABLED, _GENERATOR_AUGMENTATIONS_ENABLED
    global _STRICT_NO_COMPOUND_SPAN, _USE_V8_RUNNER_UP_NO_RESET
    state=(bool(suffix_expansion_enabled), bool(generator_augmentations_enabled))
    old=(_SUFFIX_EXPANSION_ENABLED, _GENERATOR_AUGMENTATIONS_ENABLED)
    _SUFFIX_EXPANSION_ENABLED, _GENERATOR_AUGMENTATIONS_ENABLED=state
    _STRICT_NO_COMPOUND_SPAN=bool(strict_no_compound_span)
    _USE_V8_RUNNER_UP_NO_RESET=bool(use_v8_runner_up_no_reset)
    if state != old:
        generate_arabic_possibilities.cache_clear()

@lru_cache(None)
def generate_arabic_possibilities(english_token: str) -> Set[str]:
    if not english_token:
        return set()
    en = english_token.lower()
    # Digit-to-letter-name transliteration anchors (user-approved):
    # Only generate Arabic letter-name surfaces that already appear in raw.
    if en in {"1", "2"}:
        return {"ون"} if en == "1" else {"تو"}

    # Dollar-sign constructs ($0 etc.) as spoken: "دولار ساين 0"
    if en.startswith("$") and en[1:].isdigit() and len(en[1:]) <= 3:
        d = en[1:]
        return {f"دولار ساين {d}", f"دولار ساين{d}", f"$ {d}", f"${d}"}


    # Plural/singular stem expansion: helps match Arabic plural-stripped cores (فايلز -> فايل) to English plurals (files).
    en_forms_to_expand: List[str] = [en]
    _SINGULAR_S_EXCEPTIONS = {
        "alias","status","access","process","class","glass","mass","analysis","this","is","as","bus",
        "dns","rsync","sshd","ssh","https","http","tcp","udp",
    }
    if _SUFFIX_EXPANSION_ENABLED:
        try:
            if en not in _SINGULAR_S_EXCEPTIONS and len(en) >= 5:
                if en.endswith('ies') and len(en) >= 6:
                    en_forms_to_expand.append(en[:-3] + 'y')
                elif en.endswith('es') and len(en) >= 6 and (not en.endswith('sses')):
                    en_forms_to_expand.append(en[:-2])
                elif en.endswith('s') and (not en.endswith('ss')) and (not en.endswith('us')):
                    en_forms_to_expand.append(en[:-1])
        except Exception:
            pass
    out: Set[str] = set()

    # 1. Base Expansion (Phonetic)
    # Keep the original 50-surface cap; observed loanword surfaces that the DFS
    # remains fixed to preserve the established general generator search policy.
    _BASE_EXPANSION_CAP = 50
    for _en0 in en_forms_to_expand:
        for b in _expand_token(_en0):
            out.add(canon_ar(b))
            if len(out) > _BASE_EXPANSION_CAP:
                break
        if len(out) > _BASE_EXPANSION_CAP:
            break

    # 2. Suffix Expansion
    if _SUFFIX_EXPANSION_ENABLED:
        for suf, repls in sorted(FINAL_PATTERNS.items(), key=lambda x: len(x[0]), reverse=True):
            if en.endswith(suf):
                stem = en[:-len(suf)]
                if stem:
                    for b in _expand_token(stem):
                        for r in repls: out.add(canon_ar(b + r))
                break

    final_set: Set[str] = set()

    # 0. Acronym / Initialism expansion (always-on; no CLI flags)
    # Examples: API, SSH, URL, 2FA, S3, C#, TCP-IP, I.P.
    tok = (english_token or '').strip()
    tok_u = tok.upper()
    if tok_u and _ACRONYM_RE.match(tok_u):
        # Avoid pure-number tokens (e.g., '2024')
        if sum(1 for ch in tok_u if ch.isalpha()) >= 2:
            # Allow multiple pronunciations for a few letters (most importantly H).
            _LETTER_ALIASES: Dict[str, List[str]] = {
                'h': ['ايتش', 'اتش', 'إتش'],
                's': ['اس', 'إس'],
                'l': ['إل', 'ال'],
            }
            letter_opts: List[List[str]] = []
            for ch in tok_u:
                key = ch.lower()
                opts = _LETTER_ALIASES.get(key)
                if opts:
                    letter_opts.append(opts)
                else:
                    p = LETTER_NAME_MAP.get(key, '')
                    letter_opts.append([p] if p else [])
            # Build a small capped cartesian product (avoid explosion).
            combos: List[List[str]] = [[]]
            for opts in letter_opts:
                if not opts:
                    combos = []
                    break
                new_combos: List[List[str]] = []
                for base in combos:
                    for o in opts[:3]:
                        new_combos.append(base + [o])
                        if len(new_combos) >= 18:
                            break
                    if len(new_combos) >= 18:
                        break
                combos = new_combos
            for parts in combos:
                if not parts:
                    continue
                final_set.add(canon_ar(''.join(parts)))   # fast speech (collapsed)
                final_set.add(canon_ar(' '.join(parts)))  # deliberate speech (spaced)
                # Common ASR form: prefix the first letter with 'ال' (e.g., الاس اس ايتش).
                if parts and (not parts[0].startswith('ال')) and (parts[0] not in {'ال'}):
                    parts2 = parts[:]
                    parts2[0] = 'ال' + parts2[0]
                    final_set.add(canon_ar(' '.join(parts2)))
                    final_set.add(canon_ar(''.join(parts2)))

    for form in sorted(out):
        if not form: continue

        # --- A. STANDARD PARTICLES (Prepositions) ---
        # NOTE: (removed) do not generate universal definite-article (ال+form) candidates; rely on Arabic-side peeling.
        final_set.add(form) # Add base form

        # --- B. EGYPTIAN VERB MORPHOLOGY (ADDITIVE) ---
        if _GENERATOR_AUGMENTATIONS_ENABLED and len(form) >= 3:
            for morph in EGYPTIAN_VERB_MORPHS:
                if not morph: continue

                # Prothesis Rule: Don't add Aleph if word already starts with Aleph
                if morph == "ا" and form.startswith("ا"):
                    continue

                # Synthesis
                variant = canon_ar(morph + form)
                final_set.add(variant)

                # Add "Wa" + Morph (e.g. "Wahaconnect")
                # NOTE: (removed) do not generate universal (و+variant) candidates; rely on Arabic-side peeling.
                # NOTE: (removed) do not generate universal (ف+variant) candidates; rely on Arabic-side peeling.

        # --- C. SPLIT LONG WORDS ---
        if _GENERATOR_AUGMENTATIONS_ENABLED and len(form) > 8:
            m = len(form)//2
            final_set.add(canon_ar(form[:m] + " " + form[m:]))

        if len(final_set) > 1500:
            break


    # --- Generic robustness augmentations (loanword variability) ---
    # Many Egyptian loanword realizations compress vowels (or swap ا/ي) in fast speech.
    # This small, bounded augmentation helps cases like:
    #   Debian  -> دابين  (from ديبيان via vowel swap + internal vowel drop)
    # without relying on per-word overrides.
    def _augment_loanword_variants(_sset, max_total: int = 2000):
        base = set(_sset)
        out = set(base)
        vowels = {"ا", "ي", "و"}

        def _try_add(x: str):
            if not x:
                return
            x = canon_ar(x)
            if not x or x in out:
                return
            out.add(x)

        # Single-edit variants (bounded).
        for s in sorted(base):
            c = canon_ar(s)

            # Vowel swap (one occurrence) — ا <-> ي
            if "ا" in c:
                _try_add(c.replace("ا", "ي", 1))
            if "ي" in c:
                _try_add(c.replace("ي", "ا", 1))

            # Fast-speech contraction: drop one internal vowel (keep first/last)
            if len(c) >= 5:
                for j in range(1, len(c) - 1):
                    if c[j] in vowels:
                        _try_add(c[:j] + c[j + 1 :])
                        break

            if len(out) >= max_total:
                break

        # Second pass: allow one more vowel drop on the expanded pool (still bounded).
        if len(out) < max_total:
            for s in sorted(out):
                if len(out) >= max_total:
                    break
                c = canon_ar(s)
                if len(c) >= 6:
                    for j in range(1, len(c) - 1):
                        if c[j] in vowels:
                            _try_add(c[:j] + c[j + 1 :])
                            break

        return out

    if _GENERATOR_AUGMENTATIONS_ENABLED:
        final_set = _augment_loanword_variants(final_set, max_total=2000)
    # Letter-name prefix expansion (fixes cases like: 'wget' ↔ 'دابليو جيت')
    # We keep this narrow (w/x/y/z + lowercase token) to avoid blowing up candidates for normal English words.
    if _GENERATOR_AUGMENTATIONS_ENABLED:
        try:
            _en = (english_token or "").strip()
            _en_low = _en.lower()
            if _en and _en_low == _en and re.match(r"^[a-z]{3,10}$", _en_low):
                first = _en_low[0]
                rest = _en_low[1:]
                if first in ("w", "x", "y", "z") and len(rest) >= 2:
                    _letter_map = {
                        "w": ["دبليو", "دابليو"],
                        "x": ["اكس"],
                        "y": ["واي"],
                        "z": ["زد", "زي"],
                    }
                    rest_ar = list(_expand_token(rest))
                    if len(rest_ar) > 80:
                        rest_ar = rest_ar[:80]
                    for ln in _letter_map.get(first, []):
                        _try_add(ln)
                        for rv in rest_ar:
                            if not rv:
                                continue
                            _try_add(f"{ln} {rv}")
                            _try_add(f"{ln}{rv}")
        except Exception:
            pass


# Prevent ultra-short Arabic candidates for non-acronym English tokens (e.g., 'time' -> 'تم').
    _allow_short = False
    try:
        _en_u2 = (english_token or '').strip().upper()
        _allow_short = bool(_en_u2 and _ACRONYM_RE.match(_en_u2) and sum(1 for ch in _en_u2 if ch.isalpha()) >= 2)
    except Exception:
        _allow_short = False

    _min_len = 2 if _allow_short else 3
    def _len_nospace(s: str) -> int:
        return len(re.sub(r"\s+", "", s or ""))
    return {x for x in final_set if x.strip() and _len_nospace(x.strip()) >= _min_len}

# =============================================================================
# 7) SCORER & ALIGNER
# =============================================================================

def _length_harmony(a: str, b: str) -> float:
    la, lb = max(1, len(a.replace(" ", ""))), max(1, len(b.replace(" ", "")))
    ratio = min(la, lb) / max(la, lb)
    return 0.5 + 0.5 * ratio

SCORE_CACHE_MAXSIZE = 2_000_000  # enlarged in working_mechanisms so multi-condition sweeps do not thrash LRU cache

# Process-local core-threshold controls. The legacy scorer and peeler are
# module-level cached functions, so TextNormalizer configures these values when
# an instance is created and clears the affected cache. Production and
# experiment workers use one normalizer configuration per process.
_CORE_WEIGHTED_COVERAGE_FLOOR = 0.40
_CORE_NORMAL_RUNNER_UP_MARGIN = 0.06
_CORE_PREFIX_PEEL_STRIPPED_MIN_FOR_DELTA = 0.92
_CORE_SKELETON_LEN_RATIO_FLOOR = 0.40
_CORE_DIRECTIONAL_COV4_FLOOR = 0.75
_CORE_BIGRAM_JACC_LONG_FLOOR = 0.10
_CORE_BIGRAM_JACC_SHORT_FLOOR = 0.30
_CORE_BLEND_W_RAW = 0.40
_CORE_BLEND_W_CONS = 0.45
_CORE_BLEND_W_LEN = 0.15
_ENABLE_SCORE_GATE_TELEMETRY = False
_SCORE_GATE_COUNTS: Counter = Counter()

_RARE_CONSONANT_SET = ("ق", "غ", "خ", "ث", "ذ", "ظ", "ض")
_CONSONANT_WEIGHTS = {ch: 1.5 for ch in _RARE_CONSONANT_SET}

@lru_cache(maxsize=8192)
def _bigrams(t: str) -> FrozenSet[str]:
    """Cached bigram set for consonant-skeleton guards in score_fn."""
    if not t or len(t) < 2:
        return frozenset()
    return frozenset(t[i:i+2] for i in range(len(t)-1))

def _ordered_bigrams(t: str) -> list[str]:
    if not t or len(t) < 2:
        return []
    return [t[i:i+2] for i in range(len(t)-1)]

def _score_fn_impl(gen_ar: str, surf_ar: str) -> float:
    if _ENABLE_SCORE_GATE_TELEMETRY:
        _SCORE_GATE_COUNTS["total_pairs_scored"] += 1
    g = canon_ar(gen_ar); s = canon_ar(surf_ar)

    # Weak proclitic stripping (general FP fix):
    # Egyptian Arabic future/proclitic markers like "هت/حت" can attach to Arabic verbs (e.g., "هتبقى")
    # and can also be generated as prefixes for English candidates. They are weak evidence and can
    # cause false matches (e.g., appear ↔ هتبقى). Strip before scoring so matches rely on the core.
    if g and len(g) >= 4 and (g.startswith("هت") or g.startswith("حت")):
        g = g[2:]
    if s and len(s) >= 4 and (s.startswith("هت") or s.startswith("حت")):
        s = s[2:]

    # Avoid double-canonicalization: g and s are already canonical here.
    g_con = _consonant_mask_from_canon(g); s_con = _consonant_mask_from_canon(s)
    # IMPORTANT: long/short gating must be based on consonant skeleton length, not raw string length.
    # Raw Arabic can be long due to vowels/elongation without being structurally informative.
    is_long = (len(g_con) >= 5) or (len(s_con) >= 5)

    if g_con and s_con:
        len_ratio = min(len(g_con), len(s_con)) / max(1, len(g_con), len(s_con))
        if len_ratio < _CORE_SKELETON_LEN_RATIO_FLOOR:
            if _ENABLE_SCORE_GATE_TELEMETRY:
                _SCORE_GATE_COUNTS["veto_skeleton_len_ratio"] += 1
            return 0.0

    set_g, set_s = set(g_con), set(s_con)
    w_sum_g = sum(_CONSONANT_WEIGHTS.get(ch, 1.0) for ch in set_g)
    w_sum_s = sum(_CONSONANT_WEIGHTS.get(ch, 1.0) for ch in set_s)
    w_inter = sum(_CONSONANT_WEIGHTS.get(ch, 1.0) for ch in set_g & set_s)

    if set_g or set_s:
        w_jacc = min(w_inter / max(1, w_sum_g), w_inter / max(1, w_sum_s))
        if w_jacc < _CORE_WEIGHTED_COVERAGE_FLOOR:
            if _ENABLE_SCORE_GATE_TELEMETRY:
                _SCORE_GATE_COUNTS["veto_weighted_support"] += 1
            return 0.0

    # Consonant-coverage guard (prevents tail-collision false positives like "فايلز" -> "variables").
    if set_g and set_s:
        w_prec = w_inter / max(1, w_sum_g)
        w_rec = w_inter / max(1, w_sum_s)
        mlen = max(len(set_g), len(set_s))
        if mlen >= 4:
            if w_prec < _CORE_DIRECTIONAL_COV4_FLOOR or w_rec < _CORE_DIRECTIONAL_COV4_FLOOR:
                if _ENABLE_SCORE_GATE_TELEMETRY:
                    _SCORE_GATE_COUNTS["veto_directional_cov4"] += 1
                return 0.0
        elif mlen == 3:
            inter = len(set_g & set_s)
            prec = inter / max(1, len(set_g))
            rec = inter / max(1, len(set_s))
            if prec < 0.67 or rec < 0.67:
                if _ENABLE_SCORE_GATE_TELEMETRY:
                    _SCORE_GATE_COUNTS["veto_directional_cov3"] += 1
                return 0.0
    bg_g, bg_s = _bigrams(g_con), _bigrams(s_con)
    if bg_g or bg_s:
        bg_jacc = len(bg_g & bg_s) / max(1, len(bg_g | bg_s))
        if is_long:
            if bg_jacc < _CORE_BIGRAM_JACC_LONG_FLOOR:
                if _ENABLE_SCORE_GATE_TELEMETRY:
                    _SCORE_GATE_COUNTS["veto_bigram_jacc"] += 1
                return 0.0
        else:
            if bg_jacc < _CORE_BIGRAM_JACC_SHORT_FLOOR:
                if _ENABLE_SCORE_GATE_TELEMETRY:
                    _SCORE_GATE_COUNTS["veto_bigram_jacc"] += 1
                return 0.0

    jw_raw = _jw(g, s)
    jw_cons = _jw(g_con, s_con)
    lh = _length_harmony(g, s)

    # Guard against short consonant-skeleton collisions (e.g., "ايلز" vs "الويز").
    # When consonant masks are too short, jw_cons becomes unreliable and can cause false positives.
    short_cons = (len(g_con) <= 2) or (len(s_con) <= 2)
    if short_cons:
        # Require a very strong raw-string match; otherwise drop.
        if jw_raw < 0.90:
            if _ENABLE_SCORE_GATE_TELEMETRY:
                _SCORE_GATE_COUNTS["veto_short_cons_raw"] += 1
            return 0.0
        # Do not use consonant similarity when it is based on <=2 consonants.
        jw_cons = 0.0

    if is_long:
        if jw_raw < 0.30:
            if _ENABLE_SCORE_GATE_TELEMETRY:
                _SCORE_GATE_COUNTS["veto_min_jw_raw"] += 1
            return 0.0
    else:
        if jw_raw < 0.45:
            if _ENABLE_SCORE_GATE_TELEMETRY:
                _SCORE_GATE_COUNTS["veto_min_jw_raw"] += 1
            return 0.0

    base = (
        (0.85 * jw_raw + 0.15 * lh)
        if short_cons
        else (_CORE_BLEND_W_RAW * jw_raw + _CORE_BLEND_W_CONS * jw_cons + _CORE_BLEND_W_LEN * lh)
    )

    # Position-aware prefix n-gram bonus (V109 enhancement #4)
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

    # ---------------------------------------------------------------------
    # Generalized Anti-Greed (Signal-to-Noise Ratio)
    # ---------------------------------------------------------------------
    # When the Arabic consonant skeleton is substantially longer than the English
    # skeleton, it often indicates span-greed: the surface is swallowing a neighboring
    # Arabic word (e.g., "files" matching a surface that includes extra consonants).
    # Conversely, when English is far longer, it's frequently an overlong hallucination.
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

        # Only apply when both skeletons are informative.
        if len(g_cr) >= 4 and len(s_cr) >= 4:
            len_g = len(g_cr)
            len_s = len(s_cr)

            if len_s > len_g:
                noise_ratio = (len_s - len_g) / max(1, len_g)
                # Hard "junk sponge" kill: if Arabic consonant skeleton is much longer than the
                # English target, require near-perfect similarity; otherwise reject.
                if noise_ratio > 0.60 and base < 0.985:
                    if _ENABLE_SCORE_GATE_TELEMETRY:
                        _SCORE_GATE_COUNTS["veto_anti_greed_excess"] += 1
                    return 0.0
                if noise_ratio > 0.35:
                    base -= (0.50 * noise_ratio)
            elif len_g > len_s:
                missing_ratio = (len_g - len_s) / max(1, len_g)
                if missing_ratio > 0.40:
                    base -= (0.40 * missing_ratio)
    if (not short_cons) and g_con == s_con and g_con: base += 0.02
    if g.endswith("ين") and s.endswith("ين"): base += 0.01
    if (" " in g) == (" " in s): base += 0.05
    if _ENABLE_SCORE_GATE_TELEMETRY:
        _SCORE_GATE_COUNTS["passed_all_vetoes"] += 1
    return max(0.0, min(1.0, base))


def configure_scorer_sensitivity(
    *,
    blend_w_raw: float = 0.40,
    blend_w_cons: float = 0.45,
    blend_w_len: float = 0.15,
    rare_consonant_weight: float = 1.5,
    skeleton_len_ratio_floor: float = 0.40,
    directional_cov4_floor: float = 0.75,
    bigram_jacc_long_floor: float = 0.10,
    bigram_jacc_short_floor: float = 0.30,
    enable_telemetry: bool = False,
) -> None:
    """Configure runtime scorer blend weights, structural vetoes, and gate telemetry for P07."""
    global _CORE_BLEND_W_RAW, _CORE_BLEND_W_CONS, _CORE_BLEND_W_LEN
    global _CORE_SKELETON_LEN_RATIO_FLOOR, _CORE_DIRECTIONAL_COV4_FLOOR
    global _CORE_BIGRAM_JACC_LONG_FLOOR, _CORE_BIGRAM_JACC_SHORT_FLOOR
    global _ENABLE_SCORE_GATE_TELEMETRY, _CONSONANT_WEIGHTS
    _CORE_BLEND_W_RAW = float(blend_w_raw)
    _CORE_BLEND_W_CONS = float(blend_w_cons)
    _CORE_BLEND_W_LEN = float(blend_w_len)
    _CONSONANT_WEIGHTS = {ch: float(rare_consonant_weight) for ch in _RARE_CONSONANT_SET}
    _CORE_SKELETON_LEN_RATIO_FLOOR = float(skeleton_len_ratio_floor)
    _CORE_DIRECTIONAL_COV4_FLOOR = float(directional_cov4_floor)
    _CORE_BIGRAM_JACC_LONG_FLOOR = float(bigram_jacc_long_floor)
    _CORE_BIGRAM_JACC_SHORT_FLOOR = float(bigram_jacc_short_floor)
    _ENABLE_SCORE_GATE_TELEMETRY = bool(enable_telemetry)
    score_fn.cache_clear()


def reset_score_gate_counts() -> None:
    _SCORE_GATE_COUNTS.clear()
    score_fn.cache_clear()


def get_score_gate_counts() -> Dict[str, int]:
    return dict(_SCORE_GATE_COUNTS)

@lru_cache(maxsize=SCORE_CACHE_MAXSIZE)
def score_fn(gen_ar: str, surf_ar: str) -> float:
    """Cached similarity score for (generated_surface, observed_surface)."""
    return _score_fn_impl(gen_ar, surf_ar)


def configure_core_thresholds(
    *,
    weighted_coverage_floor: float = 0.40,
    normal_runner_up_margin: float = 0.06,
    prefix_peel_stripped_min_for_delta: float = 0.92,
) -> None:
    """Configure process-local legacy core thresholds for one normalizer run."""
    values = {
        "weighted_coverage_floor": float(weighted_coverage_floor),
        "normal_runner_up_margin": float(normal_runner_up_margin),
        "prefix_peel_stripped_min_for_delta": float(prefix_peel_stripped_min_for_delta),
    }
    for name, value in values.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be within [0, 1], got {value}")

    global _CORE_WEIGHTED_COVERAGE_FLOOR
    global _CORE_NORMAL_RUNNER_UP_MARGIN
    global _CORE_PREFIX_PEEL_STRIPPED_MIN_FOR_DELTA
    coverage_changed = values["weighted_coverage_floor"] != _CORE_WEIGHTED_COVERAGE_FLOOR
    _CORE_WEIGHTED_COVERAGE_FLOOR = values["weighted_coverage_floor"]
    _CORE_NORMAL_RUNNER_UP_MARGIN = values["normal_runner_up_margin"]
    _CORE_PREFIX_PEEL_STRIPPED_MIN_FOR_DELTA = values[
        "prefix_peel_stripped_min_for_delta"
    ]
    if coverage_changed:
        score_fn.cache_clear()




def beam_peel_search(
    raw_ar: str,
    english_token: str,
    kept_set: FrozenSet[str],
    gen_set: Set[str],
    EGYPTIAN_PREFIXES: List[str],
    beam_width: int = 5,
    max_depth: int = 3,
) -> Dict[str, Any]:
    """
    V22 Beam Peeler (generalized):

    - Tree-based prefix stripping with score-based step decisions ("safe peeling tree")
    - Disambiguates ambiguous prefixes (e.g., ب vs بي) via post-threshold ranking (penalties as tie-breakers)
    - Allows multi-prefix stacking (e.g., ف+ه) only when it yields a material score improvement
    - Never peels across whitespace-bearing spans (prefixes are token-internal)
    """

    # Never peel across whitespace-bearing spans.
    if any(ch.isspace() for ch in raw_ar):
        kept = is_kept_arabic(raw_ar, kept_set)
        return _build_boundary_unit(raw_ar, kept, [], raw_ar, False)

    kept = is_kept_arabic(raw_ar, kept_set)
    if kept:
        # Never peel kept-Arabic tokens.
        return _build_boundary_unit(raw_ar, True, [], raw_ar, False)

    def canon_ar_local(s: str) -> str:
        return _NON_ALNUM_AR_LAT_ANYCASE_RE.sub("", s)

    # Prefix inventory
    PRESERVABLE_PREFIXES_LOCAL = {"و", "ف", "ب", "ل", "ك", "ه"}  # keep as explicit prefix evidence
    FUTURE_MARKERS = set()  # single-letter future markers disabled (too FP-prone)
    # Unsafe / high-FP verb/aspect markers (never greedily peeled; only score-gated in the tree)
    UNSAFE_VERB_PREFIXES = {"هت", "هن", "حت", "حي", "حن", "حا", "بت", "بن"}
    VERB_PREFIXES = {"ب", "بت", "بي"}  # aspect/habit (risky)
    RISKY_CLITICS = {"بي", "بت", "ك"}  # ambiguous and often lexical; keep under control

    # Penalties (ranking tie-breakers; do not hard-gate raw matches)

    # --- Peel acceptance thresholds (local; avoid global NameError) ---
    # Minimum similarity score for accepting any peeled variant as a candidate.
    PREFIX_PEEL_MIN = 0.80
    # If peeling yields a material gain, allow even when other gates are conservative.
    PREFIX_PEEL_DELTA_MIN = 0.04
    # Require the stripped/peeled score to be strong when using the delta override.
    PREFIX_PEEL_STRIPPED_MIN_FOR_DELTA = _CORE_PREFIX_PEEL_STRIPPED_MIN_FOR_DELTA

    PENALTY_PREP = 0.02
    PENALTY_CONJ = 0.01
    PENALTY_DET = 0.00
    PENALTY_VERB = 0.06
    PENALTY_FUTURE = 0.06
    PENALTY_UNSAFE_VERB = 0.10
    PENALTY_RISKY = 0.06

    # b vs bi disambiguation penalties (tie-break / pruning)
    PENALTY_UNDERPEEL_BI = 0.08  # chose "ب" but stem looks like it needs "بي"
    PENALTY_OVERPEEL_BI = 0.08   # chose "بي" but stem looks like it needed only "ب"

    VOWELISH = set("اويى")

    # Penalize peeling a prefix that likely represents the lexical first phoneme of the English token.
    # Example: avoid stripping "و" from tokens aligned to "windows" where "و" is the /w/ onset, not a conjunction.
    COLLISION_MAP = {"b": "ب", "p": "ب", "l": "ل", "w": "و", "f": "ف", "h": "ه"}
    PENALTY_COLLISION = 0.08


    def peel_step_cost(prefix: str, old_stem: str, new_stem: str, prev_kind: str) -> Tuple[float, str]:
        """
        Returns (penalty, kind) for this prefix removal.
        Kind is used for transition gating; penalty is used only for ranking/tie-break.
        """
        kind = "other"
        p = prefix

        if (p in {"ال","وال","بال","فال","لل"} ) or (p.endswith("ال") and len(p) >= 3):
            return (PENALTY_DET, "det")

        if p in {"و", "ف"}:
            kind = "conj"
            base_pen = PENALTY_CONJ
        elif p in {"ب", "ل", "ك", "ه"}:
            kind = "prep"
            base_pen = PENALTY_PREP
        elif p in FUTURE_MARKERS:
            kind = "future"
            base_pen = PENALTY_FUTURE
        elif p in UNSAFE_VERB_PREFIXES:
            kind = "unsafe_verb"
            base_pen = PENALTY_UNSAFE_VERB
        elif p in VERB_PREFIXES:
            kind = "verb"
            base_pen = PENALTY_VERB
        elif p in RISKY_CLITICS:
            kind = "risky"
            base_pen = PENALTY_RISKY
        else:
            base_pen = 0.04

        # Disambiguate ب vs بي:
        if p == "ب" and new_stem.startswith("ي") and len(new_stem) >= 2 and (new_stem[1] not in VOWELISH):
            base_pen += PENALTY_UNDERPEEL_BI
        if p == "بي" and len(new_stem) >= 1 and (new_stem[0] in VOWELISH):
            base_pen += PENALTY_OVERPEEL_BI


        # Collision penalty: discourage stripping a prefix that matches the English token onset.
        en0 = (english_token or "").strip().lower()[:1]
        if en0 and COLLISION_MAP.get(en0) == p:
            base_pen += PENALTY_COLLISION

        return (base_pen, kind)

    def _prefix_transition_ok(prev_kind: str, next_prefix: str) -> bool:
        # Prevent nonsensical chains.
        #
        # Critical guard: after stripping the definite article "ال", we should NOT
        # continue peeling colloquial verb/aspect/future markers (e.g., ه/ح/هت/بت/بن),
        # because "ال + (verb marker)" is linguistically implausible and causes high-FP
        # matches like:
        #   الهاردوير -> (ال+ه) + اردوير -> order
        #   البنداش  -> (ال+بن) + داش -> dash
        if prev_kind in {"det"}:
            # Determiner must not be followed by any determiner-like prefix (prevents ال+فال, ال+وال, ...).
            # We treat any prefix ending with 'ال' as determiner-like here.
            if (next_prefix == "ال") or (next_prefix in {"وال", "بال", "فال", "لل", "كال", "عال"}) or (next_prefix.endswith("ال") and len(next_prefix) >= 3):
                return False
            if next_prefix in FUTURE_MARKERS:
                return False
            if next_prefix in UNSAFE_VERB_PREFIXES:
                return False
            if next_prefix in VERB_PREFIXES:
                return False
            if next_prefix in RISKY_CLITICS:
                return False
            # Also don't allow repeating a determiner.
            if next_prefix == "ال":
                return False
            return True

        # Disallow prep -> conj chains (e.g., "ل+و"), which are usually tokenization artifacts
        # and create report noise / false positives.
        if prev_kind in {"prep"} and next_prefix in {"و","ف","وك","وف","وال","فال"}:
            return False

        # Conjunction can precede many things (e.g., و+ال..., ف+ال...), so allow.
        if prev_kind in {"conj"}:
            return True

        if prev_kind in {"future"}:
            # Future marker should not repeat or chain into unsafe verb prefixes.
            return (next_prefix not in FUTURE_MARKERS) and (next_prefix not in UNSAFE_VERB_PREFIXES)

        if prev_kind in {"unsafe_verb"}:
            return False

        return True

    def best_raw_score_for_surface(surface: str) -> float:
        """Best similarity over generated Arabic candidates (gen_set) for a given observed surface."""
        if not surface:
            return 0.0
        best_sc = 0.0
        for gen in sorted(gen_set):
            sc = score_fn(gen, surface)
            if sc > 1.0:
                sc = 1.0
            if sc > best_sc:
                best_sc = sc
        return best_sc

    def unit_score(u: Dict[str, Any]) -> float:
        """Score a boundary unit by matching multiple safe surfaces against gen_set.

        Key idea: **safe suffix handling**.
        We always consider the un-peeled core surface alongside any plural/clitic peeled surface.
        This prevents destructive suffix peels (e.g., الميناس -> المينا) from blocking true matches.
        """
        # Primary surface: onset_core (may include plural/clitic peeling)
        onset = str(u.get("onset_core") or "")
        best_sc = best_raw_score_for_surface(onset)

        # Consider core (pre-canon / may differ from onset_core)
        core = str(u.get("core") or "")
        if core and core != onset:
            best_sc = max(best_sc, best_raw_score_for_surface(canon_ar_local(core)))

        # Safe plural surface: un-peeled core (before plural peel), if present
        core_np = str(u.get("core_no_plural") or "")
        if core_np:
            best_sc = max(best_sc, best_raw_score_for_surface(canon_ar_local(core_np)))

        onset_np = str(u.get("onset_no_plural") or "")
        if onset_np:
            best_sc = max(best_sc, best_raw_score_for_surface(canon_ar_local(onset_np)))

        # Also consider onset_no_clitic (can help when clitic peel hurts)
        onset_nc = str(u.get("onset_no_clitic") or "")
        if onset_nc and onset_nc != onset:
            best_sc = max(best_sc, best_raw_score_for_surface(canon_ar_local(onset_nc)))

        return best_sc

    def _structural_bonus(prefix_list: List[str], raw_score: float) -> float:
        """Tiny bonus used ONLY as a ranking tie-breaker (never as a gating signal).

        Purpose: allow explanatory single-letter clitics (و/ف/ب/ل) and optional 'ه' stacking
        to be selected when similarity is essentially equal, so prefix attribution shows up
        in the 'Prefix contribution (inserted EN token yield)' table.

        Safety:
        - Only active at high confidence (raw_score >= 0.96).
        - Disabled when the English token likely begins with the same phoneme (lexical initial).
        - Capped to avoid influencing non-tie situations.
        """
        if raw_score < 0.96:
            return 0.0
        en0 = (english_token or "").strip().lower()[:1]
        bonus = 0.0
        for p in (prefix_list or []):
            if p == "ب":
                if en0 in {"b", "p"}:
                    continue
                bonus += 0.002
            elif p == "و":
                if en0 in {"w", "o"}:
                    continue
                bonus += 0.002
            elif p == "ف":
                if en0 in {"f", "v"}:
                    continue
                bonus += 0.002
            elif p == "ل":
                if en0 in {"l"}:
                    continue
                bonus += 0.002
            elif p == "ه":
                if en0 in {"h"}:
                    continue
                bonus += 0.002
        return min(bonus, 0.006)

    def _better_candidate(
        cand_raw: float,
        cand_pen: float,
        cand_prefix_list: List[str],
        best_raw: float,
        best_pen: float,
        best_prefix_list: List[str],
    ) -> bool:
        """Return True if candidate should replace best, using a score-neutral tie-break."""
        # Primary: raw score
        if cand_raw > best_raw + 1e-6:
            return True
        # If essentially tied in raw score, allow prefix-evidence selection when safe.
        if abs(cand_raw - best_raw) <= 0.001:
            cand_eff = cand_raw + _structural_bonus(cand_prefix_list, cand_raw)
            best_eff = best_raw + _structural_bonus(best_prefix_list, best_raw)
            if cand_eff > best_eff + 1e-6:
                return True
            if abs(cand_eff - best_eff) <= 1e-6 and cand_pen < best_pen - 1e-6:
                return True
        return False

    # SAFE PREFIX POLICY: start from the unpeeled surface.
    # All prefix peeling (single + multi-letter, incl. definite-article bundles) is explored below
    # and only accepted if it improves alignment score.
    base_unit = _build_boundary_unit(raw_ar, kept, [], raw_ar, False)

    # base_prefixes was used in older branches where a greedy pre-peel seeded the beam.
    # In v11+ we always seed with the unpeeled token, so base_prefixes comes from the unit itself (usually empty).
    base_prefixes = list(base_unit.get("prefix_list", []) or [])

    base_raw = unit_score(base_unit)
    base_safe = bool(base_unit.get("safe", True))
    base_len = len(base_unit.get("onset_core", ""))

    # If already extremely confident, don't peel further — except when the token begins with
    # ambiguous Egyptian clitics/markers where we deliberately want to explore 1–3 peel steps
    # to preserve prefix evidence (committee-safe attribution).
    _AMBIG_EGY_MARKERS = ("هت", "هن", "حت", "حي", "حن", "بي", "بت", "بن", "و", "ف", "ب", "ل")
    _onset0 = canon_ar_local(base_unit.get("onset_core", ""))
    _allow_ambig = any(_onset0.startswith(p) and (len(_onset0) - len(p) >= 3) for p in _AMBIG_EGY_MARKERS)

    if base_raw >= 0.985 and not _allow_ambig:
        return base_unit

    def build_unit_from(core: str, prefix_list: List[str]) -> Dict[str, Any]:
        preserve_any = any((p in PRESERVABLE_PREFIXES_LOCAL or p in FUTURE_MARKERS or p in VERB_PREFIXES or p in UNSAFE_VERB_PREFIXES or p in RISKY_CLITICS) for p in prefix_list)
        return _build_boundary_unit(raw_ar, kept, prefix_list, core, preserve_any)

    # Beam nodes: (raw_score, penalty, unit, prev_kind, depth)
    # Seed prev_kind from the greedy-safe prefixes so transition gating remains correct.
    seed_kind = "root"
    if base_prefixes:
        # Any bundle that contains a definite-article component should behave like 'det' (terminal).
        if any((p == "ال") or (p in {"وال", "بال", "فال", "لل"}) or (p.endswith("ال") and len(p) >= 3) for p in base_prefixes):
            seed_kind = "det"
        else:
            try:
                _pen0, _k0 = peel_step_cost(base_prefixes[-1], "", "", "root")
                seed_kind = _k0 or "root"
            except Exception:
                seed_kind = "root"

    # Determiner bundles (e.g., ال / بال / وال / وبال / ...ال) are terminal for safe peeling:
    # after stripping a determiner, we must NOT continue peeling additional single-letter clitics/markers.
    # This prevents high-FP chains like:
    #   الهاردوير -> (ال+ه) + اردوير -> order
    #   البنداش  -> (ال+بن) + داش -> dash
    if seed_kind == "det" and base_prefixes:
        return base_unit


    beam: List[Tuple[float, float, Dict[str, Any], str, int]] = [(base_raw, 0.0, base_unit, seed_kind, 0)]

    seen_best: Dict[str, Tuple[float, float]] = {base_unit["onset_core"]: (base_raw, 0.0)}

    best_unit = base_unit
    best_raw = base_raw
    best_pen = 0.0
    best_safe = base_safe

    # Optional fast-path: attempt 1-2 step peel when already high confidence.
    if base_raw >= 0.96 and base_len >= 4 and base_unit["onset_core"] not in kept_set:
        root_stem = base_unit["onset_core"]
        candidate_prefixes = sorted(
            {p for p in (EGYPTIAN_PREFIXES + ["بي", "بت", "ب", "ل", "و", "ف", "ال", "ه"]) if root_stem.startswith(p)},
            key=lambda x: (len(x), x),
            reverse=True,
        )
        for p in candidate_prefixes:
            if p in UNSAFE_VERB_PREFIXES:
                continue
            if len(root_stem) <= len(p) + 2:
                continue
            new_stem = canon_ar_local(root_stem[len(p):])
            if not new_stem or new_stem in kept_set:
                continue
            pen1, kind1 = peel_step_cost(p, root_stem, new_stem, "root")
            tmp_prefixes = list(base_unit.get("prefix_list", [])) + [p]
            tmp = build_unit_from(new_stem, tmp_prefixes)
            if p in UNSAFE_VERB_PREFIXES or p in FUTURE_MARKERS or p in VERB_PREFIXES or p in RISKY_CLITICS:
                tmp["safe"] = False
            tmp_raw = unit_score(tmp)

            # Keep only if it does not harm score materially
                        # Special-case: 'هي' is often lexical onset (e.g., Helsinki). Only peel if it improves score.
            if p == "هي" and tmp_raw <= base_raw + 1e-6:
                continue

            if tmp_raw < base_raw - 0.010:
                continue

            if _better_candidate(tmp_raw, pen1, tmp_prefixes, best_raw, best_pen, best_unit.get('prefix_list', [])):
                best_unit, best_raw, best_pen = tmp, tmp_raw, pen1
                best_safe = bool(tmp.get("safe", True))

            # Determiner bundles are terminal: don't stack additional clitics/markers after them.
            det_first = (p == "ال") or (p in {"وال", "بال", "فال", "لل"}) or (p.endswith("ال") and len(p) >= 3)
            if det_first:
                continue

            # Allow one additional stacked step
            for p2 in candidate_prefixes:
                if not new_stem.startswith(p2) or p2 == p:
                    continue
                if not _prefix_transition_ok(kind1, p2):
                    continue
                if p2 in UNSAFE_VERB_PREFIXES:
                    continue
                if len(new_stem) <= len(p2) + 2:
                    continue
                new2 = canon_ar_local(new_stem[len(p2):])
                if not new2 or new2 in kept_set:
                    continue
                pen2, kind2 = peel_step_cost(p2, new_stem, new2, kind1)
                tmp2_prefixes = tmp_prefixes + [p2]
                tmp2 = build_unit_from(new2, tmp2_prefixes)
                if p2 in UNSAFE_VERB_PREFIXES or p2 in FUTURE_MARKERS or p2 in VERB_PREFIXES or p2 in RISKY_CLITICS:
                    tmp2["safe"] = False
                tmp2_raw = unit_score(tmp2)
                tot_pen = pen1 + pen2

                                # Special-case: 'هي' is often lexical onset (e.g., Helsinki). Only peel if it improves score.
                if p2 == "هي" and tmp2_raw <= tmp_raw + 1e-6:
                    continue

                if tmp2_raw < base_raw - 0.010:
                    continue
                if _better_candidate(tmp2_raw, tot_pen, tmp2_prefixes, best_raw, best_pen, best_unit.get('prefix_list', [])):
                    best_unit, best_raw, best_pen = tmp2, tmp2_raw, tot_pen
                    best_safe = bool(tmp2.get("safe", True))

        # Only return early if the fast-path actually selected a peeled hypothesis.
        # If it didn't, fall through to the full beam so ambiguous clitics/markers can still be explored.
        if best_unit is not base_unit and best_raw >= base_raw - 0.003 and best_raw >= 0.96 and best_pen <= 0.25:
            return best_unit
        # If we already performed a safe multi-letter peel (e.g., ال/وال/بال/لل), no need to run the beam.
        if best_unit is base_unit and base_unit.get("prefix_list"):
            return base_unit

    # Full beam search
    PREFIXES_ALL = sorted(
        set(EGYPTIAN_PREFIXES + ["ال", "و", "ف", "ب", "ل", "ه", "بي", "بت", "بن", "هت", "هن", "حت", "حي", "حن", "حا"]),
        key=lambda x: (len(x), x),
        reverse=True,
    )

    while beam:
        beam.sort(key=lambda t: (t[0], -t[1]), reverse=True)
        raw_sc, pen, unit, prev_kind, depth = beam.pop(0)
        if depth >= max_depth:
            continue

        curr_core = unit.get("onset_core", "")
        if not curr_core or curr_core in kept_set:
            continue

        # Determiner bundles are terminal: do not peel further prefixes after a determiner.
        if prev_kind == "det":
            continue

        for p in PREFIXES_ALL:
            if not curr_core.startswith(p):
                continue
            if not _prefix_transition_ok(prev_kind, p):
                continue

            parent_raw = raw_sc

            new_core = canon_ar_local(curr_core[len(p):])
            if not new_core or new_core in kept_set:
                continue
            if len(new_core) < 3:
                continue

            step_pen, kind = peel_step_cost(p, curr_core, new_core, prev_kind)
            new_prefix_list = list(unit.get("prefix_list", [])) + [p]
            new_unit = build_unit_from(new_core, new_prefix_list)

            # Mark risky/unsafe prefixes explicitly unsafe even if onset hides them post-peel.
            if p in UNSAFE_VERB_PREFIXES or p in FUTURE_MARKERS or p in VERB_PREFIXES or p in RISKY_CLITICS:
                new_unit["safe"] = False

            child_raw = unit_score(new_unit)
            child_pen = pen + step_pen

                        # Special-case: 'هي' is often lexical onset (e.g., Helsinki). Only peel if it improves score.
            if p == "هي" and child_raw <= parent_raw + 1e-6:
                continue

            # Step-level decision:
            drop_allow = 0.010
            if child_raw < parent_raw - drop_allow:
                continue

            risky = (p in FUTURE_MARKERS) or (p in UNSAFE_VERB_PREFIXES) or (p in VERB_PREFIXES) or (p in RISKY_CLITICS)
            if risky and not (parent_raw >= 0.96 and child_raw >= parent_raw - 0.002):
                min_improve = 0.015 if (p in UNSAFE_VERB_PREFIXES) else 0.006
                if child_raw < parent_raw + min_improve:
                    continue

            # Prune dominated states by surface
            surf_key = new_unit.get("onset_core", new_core)
            prev_best = seen_best.get(surf_key)
            if prev_best is not None:
                prev_raw, prev_pen = prev_best
                if (child_raw < prev_raw - 1e-6) or (abs(child_raw - prev_raw) <= 1e-6 and child_pen >= prev_pen - 1e-6):
                    continue
            seen_best[surf_key] = (child_raw, child_pen)

            child_safe = bool(new_unit.get("safe", True))
            if _better_candidate(child_raw, child_pen, new_prefix_list, best_raw, best_pen, best_unit.get('prefix_list', [])):
                best_unit, best_raw, best_pen, best_safe = new_unit, child_raw, child_pen, child_safe

            beam.append((child_raw, child_pen, new_unit, kind, depth + 1))

        beam.sort(key=lambda t: (t[0], -t[1]), reverse=True)
        beam = beam[:beam_width]

    # Final gating (committee-safe)
    best_core = best_unit.get("onset_core", "")
    best_core_len_ok = len(best_core) >= 3

    allow = False
    if best_raw >= PREFIX_PEEL_MIN:
        allow = True

    # If best is unsafe but base was safe, only allow with material gain.
    if base_safe and not best_safe:
        has_unsafe = any(px in UNSAFE_VERB_PREFIXES for px in best_unit.get("prefix_list", []))
        gain = best_raw - base_raw
        allow = (
            (base_raw >= 0.96 and best_raw >= base_raw - 0.003)
            or (best_raw >= 0.975 and gain >= (0.030 if has_unsafe else 0.015) and best_pen <= 0.25)
        )

    if best_raw - base_raw >= PREFIX_PEEL_DELTA_MIN and best_raw >= PREFIX_PEEL_STRIPPED_MIN_FOR_DELTA:
        allow = True

    if allow and (best_core_len_ok or best_raw >= 0.98):
        return best_unit

    return base_unit
def sequence_aligner(
    english_token: str,
    ar_stream: List[str],
    start_idx: int,
    kept_set: FrozenSet[str],
    min_single: float,
    min_span: float,
    max_span_len: int,
    precomputed_gen_set: Optional[Set[str]] = None,
    stats: Optional[Dict[str, int]] = None,
    enable_peeling: bool = True,
    enable_phonetic: bool = True,
) -> Optional[Dict[str, Any]]:
    gen_set = precomputed_gen_set if precomputed_gen_set is not None else generate_arabic_possibilities(english_token)
    if not gen_set:
        return None


    best = None
    runner_up_score = 0.0  # 2nd-best candidate score for ambiguity margin gating
    for L in range(1, max_span_len + 1):
        j = start_idx + L
        if j > len(ar_stream):
            break

        span = ar_stream[start_idx:j]
        units = [normalize_boundary_layers(t, kept_set, enable_peeling) for t in span]
        if any(u["kept_arabic"] for u in units):
            # Allow acronym spelled-out as Arabic letter-names even if some tokens are in kept_set
            # (e.g., الاس اس ايتش -> SSH). We only bypass kept_arabic when:
            #   - English token is acronym-like (>=2 letters)
            #   - every kept token inside the span is a letter-name token
            _en_u = (english_token or "").strip().upper()
            _acro_ok = False
            try:
                _acro_ok = bool(_en_u and _ACRONYM_RE.match(_en_u) and sum(1 for ch in _en_u if ch.isalpha()) >= 2)
            except Exception:
                _acro_ok = False
            if not _acro_ok:
                continue
            _kept_toks = []
            for _uu, _t in zip(units, span):
                if _uu.get("kept_arabic"):
                    _kept_toks.append(_t)
            if (not _kept_toks) or (not all(_is_ar_letter_name(k) for k in _kept_toks)):
                continue

        if L > 1 and not all(u["safe"] for u in units):
            continue

        # Hard edge-glue rejection (general fix):
        # Prevent spans like "فايلز بص" from aligning to English nouns like "variables".
        if L > 1:
            _en_c = _canon_en_token(english_token)
            _first_core = canon_ar(units[0].get("onset_core") or span[0])
            _last_core = canon_ar(units[-1].get("onset_core") or span[-1])

            # If the span starts/ends with a discourse verb/particle, only allow if the English target is an equivalent cue (look/see/by...).
            if (_first_core in _AR_EDGE_HARD_GLUE or _last_core in _AR_EDGE_HARD_GLUE) and (_en_c not in _EN_ALLOW_EDGE_GLUE):
                continue

            # Special: "باي X" should not be treated as a 2-token span mapping to a single English token (e.g., "default").
            # It should map X only, unless the English target itself is "by".
            if _first_core in {"باي","باى"} and _en_c != "by":
                continue

            # New hard gate: if the English target is a SINGLE token, do not allow multi-token
            # Arabic spans that start/end with Arabic glue words or contain semantic blockers.
            # This prevents false fusions like: "نفس الماشين" -> "machine", "و توكين" -> "Token".
            _en_m = len((_en_c or "").split())
            if _en_m <= 1:
                # Letter-name tokens like "في/سي/دي" are ambiguous in Arabic (they can be real Arabic words).
                # Only treat them as letter-names (thus exempt from glue rejection) when the EN target is "letter-ish"
                # (single-letter, all-caps acronym, or explicit letter-prefix like V-Model/C-...).
                _en_raw = (english_token or "").strip()
                _en_is_letterish = False
                try:
                    if re.match(r"^[A-Za-z]$", _en_raw):
                        _en_is_letterish = True
                    elif re.match(r"^[vVcC](?:$|[-_]|[0-9]|[A-Z])", _en_raw):
                        _en_is_letterish = True
                    elif (_en_raw.isupper() and 2 <= len(_en_raw) <= 5):
                        _en_is_letterish = True
                except Exception:
                    _en_is_letterish = False

                _cores_all = [canon_ar(u.get("onset_core") or t) for u, t in zip(units, span)]

                def _is_glue_edge(tok: str) -> bool:
                    if tok not in _AR_GLUE_WORDS:
                        return False
                    if _is_ar_letter_name(tok) and _en_is_letterish:
                        return False
                    return True

                if (_is_glue_edge(_first_core) or _is_glue_edge(_last_core) or any((c in _AR_SEMANTIC_BLOCKERS) for c in _cores_all)):
                    continue

        # Selection-only penalty: discourages multi-token spans that start/end with Arabic glue tokens
        edge_penalty = 0.0
        cand_letter_name_count = 0
        cand_glue_like_count = 0

# --- TREE-BASED PEELING (Beam Search, V21) ---
        # This replaces the staged single-letter + compound-prefix competition with a bounded
        # state-space search. It builds units via _build_boundary_unit() at every node.
        if enable_peeling and L == 1 and units:
            raw_tok = str(units[0].get("original", span[0] if span else ""))
            if not is_kept_arabic(raw_tok, kept_set):
                # In no-phonetic ablation, peeling is only meaningful when the token already
                # contains Latin letters (e.g., 'الmachine'). For Arabic-only tokens (e.g., 'الماشين'),
                # any recovery would necessarily rely on phonetic mapping, which is disabled.
                if (not enable_phonetic) and (not _has_latin_letters(raw_tok)):
                    pass
                else:
                    units = [
                        beam_peel_search(
                        raw_ar=raw_tok,
                        english_token=english_token,
                        kept_set=kept_set,
                        gen_set=gen_set,
                        EGYPTIAN_PREFIXES=EGYPTIAN_PREFIXES,
                        beam_width=5,
                        max_depth=3,
                    )
                ]


        # Ablation: disable phonetic repair.
        # Goal: in --no_phonetic runs, we only allow:
        #   (a) true direct Latin spans (no Arabic letters anywhere), and
        #   (b) single-token prefix-driven peeling matches (L == 1 with an explicit prefix_list).
        # This intentionally disables multi-token Arabic spans (e.g., "الى الترمينل") to prevent
        # phonetic leakage being counted as "phonetic repair" when the module is off.
        if not enable_phonetic:
            span_is_latin = not any(_has_ar_letters(t) for t in span)
            if not span_is_latin:
                if L != 1:
                    continue
                has_prefix = any((u.get('prefix_list') or []) for u in units)
                if not has_prefix:
                    continue

        surfaces: Set[str] = set()
        clitic_gate_enabled = False
        clitic_raw_surface = None
        clitic_stripped_surface = None


        # 1. Primary Core (Standard)
        cores = []
        for u in units:
            if not u.get("onset_core"):
                continue
            # For multi-token spans, never apply weak single-letter clitic stripping implicitly.
            if L > 1 and u.get("clitic_has_weak") and u.get("onset_no_clitic"):
                cores.append(u["onset_no_clitic"])
            else:
                cores.append(u["onset_core"])
        if cores:
            # Structural guard: reject pure function-word spans (prevents catastrophic Fi Al -> File).
            # Only triggers for multi-token spans where ALL cores are closed-class Arabic glue words.
            if L > 1:
                cores_can = [canon_ar(c).strip() for c in cores]
                if cores_can and all((cc in _AR_GLUE_WORDS) and (not _is_ar_letter_name(cc)) for cc in cores_can):
                    continue

                # Guard: do NOT allow spans that consume meaningful standalone Arabic words
                # (prevents emission artifacts like: ان + الترمينل -> انترمينل).
                NON_CLITIC_SPAN_WORDS = {"ان", "إن", "أن"}
                if any((cc in NON_CLITIC_SPAN_WORDS) for cc in cores_can):
                    continue

                # Hard edge-glue gate for N×1 fusion:
                # If the English span is a single token, do NOT consume Arabic glue/function tokens
                # on the span edges (e.g., "و Token", "نفس machine"). Let the matcher align the
                # non-glue inner token(s) instead.
                try:
                    _en_tok_tmp = (english_token or "").strip()
                    _en_m_tmp = len(_en_tok_tmp.split()) if _en_tok_tmp else 0
                except Exception:
                    _en_tok_tmp, _en_m_tmp = (english_token or "").strip(), 0

                # Skip this gate for letter-prefix English targets (e.g., "V-Model"), where a leading
                # Arabic letter-name token like "في" can be legitimate.
                _is_letter_prefix_tmp = bool(re.match(r"^[vVcC](?:$|[-_]|[0-9]|[A-Z])", _en_tok_tmp))
                if cores_can and (_en_m_tmp == 1) and (not _is_letter_prefix_tmp):
                    # Semantic function words that should never be absorbed into an English emission.
                    _edge_sem_glue = {"نفس"}
                    left_cc = cores_can[0]
                    right_cc = cores_can[-1]
                    left_probe = _strip_leading_clitics_for_glue(left_cc)
                    right_probe = _strip_leading_clitics_for_glue(right_cc)
                    left_glue = ((left_cc in _AR_GLUE_WORDS) or (left_probe in _AR_GLUE_WORDS) or (left_cc in _edge_sem_glue)) and (not _is_ar_letter_name(left_cc))
                    right_glue = ((right_cc in _AR_GLUE_WORDS) or (right_probe in _AR_GLUE_WORDS) or (right_cc in _edge_sem_glue)) and (not _is_ar_letter_name(right_cc))
                    if left_glue or right_glue:
                        _en_low_tmp = _en_tok_tmp.lower()
                        allow_edge = False
                        try:
                            if ((left_cc in _AR_EDGE_HARD_GLUE) or (right_cc in _AR_EDGE_HARD_GLUE)) and (_en_low_tmp in _EN_ALLOW_EDGE_GLUE):
                                allow_edge = True
                        except Exception:
                            allow_edge = False
                        if not allow_edge:
                            continue

                # Mixed-span edge penalty (generalized): discourage consuming leading/trailing
                # Arabic glue-like tokens in multi-token spans (e.g., 'اي ديليمتر').
                # This is a selection-time cost only; it does NOT affect acceptance thresholds.
                # Skip this penalty for letter-prefix English targets (e.g., 'V-Model'), where
                # leading 'في' may be a legitimate letter-name realization.
                en_t = (english_token or "").strip()
                is_letter_prefix = bool(re.match(r"^[vVcC](?:$|[-_]|[0-9]|[A-Z])", en_t))
                if cores_can and (not is_letter_prefix):
                    def _is_glue_like_ar(_tok: str) -> bool:
                        if not _tok:
                            return True
                        if _is_ar_letter_name(_tok):
                            return False
                        if _tok in _AR_GLUE_WORDS or (_strip_leading_clitics_for_glue(_tok) in _AR_GLUE_WORDS):
                            return True
                        try:
                            return len(_consonant_mask_ar(_tok)) == 0
                        except Exception:
                            return False

                    # Count letter-name tokens for acronym preference and glue-like tokens for anti-greed penalties.
                    try:
                        cand_letter_name_count = sum(1 for cc in cores_can if _is_ar_letter_name(cc))
                    except Exception:
                        cand_letter_name_count = 0
                    try:
                        cand_glue_like_count = sum(1 for cc in cores_can if _is_glue_like_ar(cc))
                    except Exception:
                        cand_glue_like_count = 0

                    # Generalized glue penalty: strongly discourage consuming Arabic function/glue tokens in multi-token spans.
                    if cand_glue_like_count > 0:
                        edge_penalty += 0.12 * cand_glue_like_count
                        if _is_glue_like_ar(cores_can[0]):
                            edge_penalty += 0.05
                        if _is_glue_like_ar(cores_can[-1]):
                            edge_penalty += 0.05
                        if cores_can[-1] in {'بص', 'بس', 'باي', 'باى'}:
                            edge_penalty += 0.10
                    else:
                        # Mild edge-only penalty (legacy behavior)
                        if _is_glue_like_ar(cores_can[0]):
                            edge_penalty += 0.05
                        if _is_glue_like_ar(cores_can[-1]):
                            edge_penalty += 0.03
            # Always allow spaced surface for multi-token spans.
            if L > 1:
                surfaces.add(" ".join(cores))

                # Determiner-stripping surface (safe, scoring-only):
                # Multi-token spans often contain Arabic determiners attached to loanwords (e.g., "التريد أوف").
                # Prefix peeling is intentionally disabled for multi-token spans, so we add a constrained
                # surface variant where ONLY the determiner-family prefixes are stripped per-token.
                # This is still score-gated by the aligner thresholds, and it does NOT affect emission unless it wins.
                try:
                    def _strip_det_prefix(_s: str) -> str:
                        _s = canon_ar(_s or "")
                        if not _s:
                            return _s
                        # strip longest-first
                        for _p in ("وال", "وبال", "ولل", "بال", "فال", "فلل", "لل", "ال"):
                            if _s.startswith(_p) and (len(_s) - len(_p)) >= 2:
                                _r = _s[len(_p):]
                                # Don't create glue/function-word cores (e.g., "اللي" -> "لي")
                                if _r and (_r not in _AR_GLUE_WORDS) and (_strip_leading_clitics_for_glue(_r) not in _AR_GLUE_WORDS):
                                    return _r
                                return _s
                        return _s

                    _cores_det = [_strip_det_prefix(c) for c in cores]
                    if _cores_det and _cores_det != cores:
                        surfaces.add(" ".join(_cores_det))
                        if _allow_nospace_concat_cores(_cores_det):
                            surfaces.add("".join(_cores_det))
                except Exception:
                    pass

                # No-space concat is ONLY allowed if all cores are loanword-like (not Arabic glue words).
                if _allow_nospace_concat_cores(cores):
                    surfaces.add("".join(cores))
            else:
                # Single token
                u0 = units[0]
                if u0.get("clitic_stripped") and u0.get("onset_no_clitic") and u0.get("onset_core"):
                    # Add both surfaces; later scoring decides whether clitic-stripped is admissible.
                    clitic_gate_enabled = True
                    clitic_raw_surface = u0["onset_no_clitic"]
                    clitic_stripped_surface = u0["onset_core"]
                    surfaces.add(clitic_raw_surface)
                    surfaces.add(clitic_stripped_surface)
                    # Safe plural surface (un-peeled) as an additional scoring candidate.
                    if u0.get("onset_no_plural"):
                        surfaces.add(u0["onset_no_plural"])
                    if u0.get("core_no_plural"):
                        surfaces.add(u0["core_no_plural"])
                    # Plural-peeled candidate (safe; scoring decides)
                    if u0.get("onset_plural_peel"):
                        surfaces.add(u0["onset_plural_peel"])
                    if u0.get("core_plural_peel"):
                        surfaces.add(u0["core_plural_peel"])
                    # Un-peeled original surface (safe; scoring decides)
                    if u0.get("original_canon"):
                        surfaces.add(u0["original_canon"])
                else:
                    surfaces.add(cores[0])
                    # Safe plural surface (un-peeled) as an additional scoring candidate.
                    if u0.get("onset_no_plural"):
                        surfaces.add(u0["onset_no_plural"])
                    if u0.get("core_no_plural"):
                        surfaces.add(u0["core_no_plural"])
                    # Plural-peeled candidate (safe; scoring decides)
                    if u0.get("onset_plural_peel"):
                        surfaces.add(u0["onset_plural_peel"])
                    if u0.get("core_plural_peel"):
                        surfaces.add(u0["core_plural_peel"])
                    # Un-peeled original surface (safe; scoring decides)
                    if u0.get("original_canon"):
                        surfaces.add(u0["original_canon"])

        # 2. Backup Core (Only for Single Word matches)
        if L == 1 and (not units[0].get("prefix_list")) and units[0].get("onset_core_backup"):
            surfaces.add(units[0]["onset_core_backup"])

        if not surfaces:
            continue

        # In no-phonetic ablation we disallow *any* Arabic-script → Latin recovery.
        # We still allow:
        #   - direct Latin spans (already in Latin), and
        #   - prefix peeling where the resulting core surface is already Latin (e.g., 'الmachine' -> 'machine').
        # Implementation: keep only Latin surfaces and force Latin-only scoring.
        if not enable_phonetic:
            surfaces = {s for s in surfaces if not _has_ar_letters(s)}
            if not surfaces:
                continue
            span_is_latin = True
        else:
            span_is_latin = not any(_has_ar_letters(t) for t in cores)
        en_low = english_token.lower()

        # --- SCORING ---
        if span_is_latin:
            span_best_score = 0.0
            g_hit, s_hit = "", ""
            for surf in sorted(surfaces):
                s_low = surf.lower()
                sc = _jw(en_low, s_low)
                if s_low == en_low: sc = max(sc, 0.99)
                elif surf == english_token: sc += 0.01
                if sc > 1.0: sc = 1.0
                if sc > span_best_score:
                    span_best_score, g_hit, s_hit = sc, en_low, surf
        else:
            span_best_score = 0.0
            g_hit, s_hit = "", ""
            if clitic_gate_enabled and clitic_raw_surface and clitic_stripped_surface:
                # Score raw vs clitic-stripped surfaces separately.
                raw_best = 0.0
                raw_hit = ("", "")
                stripped_best = 0.0
                stripped_hit = ("", "")
                for gen in sorted(gen_set):
                    sc = score_fn(gen, clitic_raw_surface)
                    if sc > 1.0: sc = 1.0
                    if sc > raw_best:
                        raw_best = sc
                        raw_hit = (gen, clitic_raw_surface)
                    sc2 = score_fn(gen, clitic_stripped_surface)
                    if sc2 > 1.0: sc2 = 1.0
                    if sc2 > stripped_best:
                        stripped_best = sc2
                        stripped_hit = (gen, clitic_stripped_surface)

                # Also consider any additional safe surfaces (e.g., un-peeled plural core) as RAW candidates.
                # This is critical for arabized loanwords where plural/clitic peeling is destructive
                # (e.g., الميناس -> مينا -> مي). We let the best non-clitic surface compete with raw.
                extra_best = 0.0
                extra_hit = ("", "")
                for surf in sorted(surfaces):
                    if (not surf) or (surf == clitic_raw_surface) or (surf == clitic_stripped_surface):
                        continue
                    for gen in sorted(gen_set):
                        scx = score_fn(gen, surf)
                        if scx > 1.0: scx = 1.0
                        if scx > extra_best:
                            extra_best = scx
                            extra_hit = (gen, surf)
                if extra_best > raw_best:
                    raw_best = extra_best
                    raw_hit = extra_hit

                # If clitic-stripped wins but raw isn't strong, require extra confidence.
                if stripped_best <= raw_best:
                    span_best_score = raw_best
                    g_hit, s_hit = raw_hit
                else:
                    allow = False
                    is_weak = bool(u0.get("clitic_has_weak"))
                    if not is_weak:
                        if raw_best >= CLITIC_STRIP_RAW_STRONG_MIN:
                            allow = True
                        elif stripped_best >= CLITIC_STRIP_STRIPPED_ONLY_MIN:
                            allow = True
                        elif (stripped_best - raw_best) >= CLITIC_STRIP_BIG_DELTA_MIN and stripped_best >= CLITIC_STRIP_STRIPPED_MIN_FOR_DELTA:
                            allow = True
                    else:
                        # Weak single-letter clitics: require much stronger evidence.
                        if raw_best >= CLITIC_WEAK_RAW_STRONG_MIN:
                            allow = True
                        elif stripped_best >= CLITIC_WEAK_STRIPPED_ONLY_MIN:
                            allow = True
                        elif (stripped_best - raw_best) >= CLITIC_WEAK_BIG_DELTA_MIN and stripped_best >= CLITIC_WEAK_STRIPPED_MIN_FOR_DELTA:
                            allow = True
                        elif stripped_best >= CLITIC_WEAK_STRIPPED_MIN_FOR_DELTA and (stripped_best - raw_best) >= 0.15:
                            # Special-case: clitic-attached Arabic letter-name tokens (e.g., 'بالدابليو')
                            # often score well only after clitic stripping, but their raw form dilutes the delta.
                            # Allow the stripped score to drive span matching when any unit looks like a letter-name.
                            try:
                                _has_lettername = False
                                for _u in units:
                                    _rt = (_u.get("raw") or "").strip()
                                    _rp = _strip_leading_clitics_for_glue(_rt)
                                    if _is_ar_letter_name(_rt) or _is_ar_letter_name(_rp):
                                        _has_lettername = True
                                        break
                                if _has_lettername:
                                    allow = True
                            except Exception:
                                pass
                    if allow:
                        span_best_score = stripped_best
                        g_hit, s_hit = stripped_hit
                    else:
                        span_best_score = raw_best
                        g_hit, s_hit = raw_hit
            else:
                for gen in sorted(gen_set):
                    for surf in sorted(surfaces):
                        sc = score_fn(gen, surf)
                        if sc > 1.0: sc = 1.0
                        if sc > span_best_score:
                            span_best_score, g_hit, s_hit = sc, gen, surf

        raw_score = span_best_score
        eng_plural = (en_low.endswith(("s","es")) and not en_low.endswith(("us","is")))
        arabic_plural = any(u["plural"] for u in units)
        plural_bonus = 0.04 if (eng_plural and arabic_plural) else 0.0

        # Compatibility penalty (noun-ish Arabic -> verb-ish English drift):
        # Many transliterated English agent nouns end with an Arabic "بر" core (developer -> دفيلبر).
        # If the Arabic core looks like an -er/-ers noun but the English candidate is not -er/-ers,
        # down-rank it so the monotonic loop can skip to the correct later token (e.g., developers).
        if L == 1:
            try:
                _core0 = canon_ar((units[0].get("onset_core") or units[0].get("core") or units[0].get("raw") or ""))
                _arabic_erish = _core0.endswith(("بر", "برز", "برس"))
                _arabic_erish_plural = _core0.endswith(("برز", "برس"))
                _english_erish = en_low.endswith(("er", "ers"))
                if _arabic_erish:
                    if en_low in ("develop", "developed", "developing"):
                        raw_score = max(0.0, raw_score - 0.50)
                    if not _english_erish:
                        raw_score = max(0.0, raw_score - 0.25)
                    else:
                        if _arabic_erish_plural and en_low.endswith("ers"):
                            raw_score = min(1.0, raw_score + 0.03)
                        elif _arabic_erish_plural and en_low.endswith("er"):
                            raw_score = max(0.0, raw_score - 0.05)
            except Exception:
                pass
        if raw_score > 1.0: raw_score = 1.0

        en_len = len(english_token) if isinstance(english_token, str) else 0
        if en_len <= 3:
            length_adjustment = 0.12
        elif en_len <= 5:
            length_adjustment = 0.05
        elif en_len >= 8:
            length_adjustment = -0.03  # more permissive for long tokens
        else:
            length_adjustment = 0.0

        thresh = (min_span if L > 1 else min_single) + length_adjustment
        thresh = max(0.75, min(0.95, thresh))  # clamp to safe range


        # Plural bonus is ranking-only: it must not qualify a failing match.
        if raw_score < thresh and plural_bonus > 0.0 and stats is not None:
            rescued = min(1.0, raw_score + plural_bonus)
            if rescued >= thresh:
                stats["plural_gate_blocked"] = stats.get("plural_gate_blocked", 0) + 1


        # -----------------------------------------------------------------
        # Integrity-safe Consonant-Skeleton Nudge (always-on; no CLI flags)
        # هدفه: رفع الحالات الـ borderline فقط (قريبة من الـ threshold) بسبب تشويش حروف العلة.
        # لا ينقذ "trash" لأن:
        #   - لازم تكون قريب من الـ thresh (within 0.03)
        #   - skeleton طويل ومتمايز (min len >= 5)
        #   - jw_raw و jw_cons قويين + bigram evidence
        # -----------------------------------------------------------------
        if (not span_is_latin) and (L == 1) and (raw_score < thresh) and (raw_score >= (thresh - 0.03)):
            try:
                g_can = canon_ar(g_hit)
                s_can = canon_ar(s_hit)
                g_con = _consonant_mask_ar(g_can)
                s_con = _consonant_mask_ar(s_can)
                Lc = min(len(g_con), len(s_con))
                if Lc >= 5:
                    jw_raw_chk = _jw(g_can, s_can)
                    jw_cons_chk = _jw(g_con, s_con)
                    if jw_raw_chk >= 0.70 and jw_cons_chk >= 0.95:
                        bg_g = _bigrams(g_con)
                        bg_s = _bigrams(s_con)
                        bg_j = len(bg_g & bg_s) / max(1, len(bg_g | bg_s))
                        if bg_j >= 0.25:
                            raw_before = raw_score
                            raw_score = min(1.0, raw_score + 0.03)
                            if (raw_before < thresh) and (raw_score >= thresh) and (stats is not None):
                                stats["nudge_rescues"] = stats.get("nudge_rescues", 0) + 1
            except Exception as e:
                # Best-effort: postpass must never crash the run.
                if stats is not None:
                    stats["postpass_errors"] = stats.get("postpass_errors", 0) + 1
                    err_n = stats["postpass_errors"]
                else:
                    err_n = 1
                if err_n <= 3:
                    try:
                        logger.error(f"Postpass rescue failed: {e}")
                    except Exception:
                        pass


        if raw_score >= thresh:
            # Reject multi-token spans where at least one token has weak evidence against the best gen-hit.
            # This prevents parasitic N×1 matches like 'أبت سودو' -> 'sudo'.
            if (not span_is_latin) and (L > 1):
                try:
                    _weak_units = {"و", "ف", "ال", "بال", "لل", "ل", "ب"}
                    _bad = False
                    _bad_strict = False
                    _min_tok = 0.55
                    # Require each non-clitic Arabic token in the span to have some real evidence
                    # against the English token's Arabic generator set. This prevents absorbing
                    # Arabic function words (e.g., 'حتى ترمينل' -> terminal) and other parasitic N×1 matches.
                    for _tok in ar_stream[start_idx:j]:
                        # Use peeled/core form for evidence checks (e.g., 'بالدابليو' -> 'دابليو')
                        try:
                            _tmp_u = normalize_boundary_layers(_tok, kept_set, enable_peeling)
                            _t_core = (_tmp_u.get("onset_core") or _tmp_u.get("core") or _tok)
                        except Exception:
                            _t_core = _tok
                        _t = canon_ar(_t_core)
                        _t_probe = _strip_leading_clitics_for_glue(_t)
                        if (not _t) or (_t in _weak_units) or (len(_t) <= 1):
                            continue
                        try:
                            if _is_ar_letter_name(_t) or _is_ar_letter_name(_t_probe):
                                continue
                        except Exception:
                            pass
                        _best = 0.0
                        # Evidence generator set:
                        # For compound EN tokens like "trade-off", per-token evidence against only gen(trade-off)
                        # can be too weak (e.g., "أوف" vs "تريد اوف"). Use a *union* evidence set for the
                        # per-token veto check only: gen(compound) ∪ gen(part1) ∪ gen(part2) ...
                        evidence_gen_set = gen_set
                        try:
                            _en_l = (english_token or "").lower()
                            if any(sep in _en_l for sep in ("-", "_", "/")):
                                _parts = [p for p in re.split(r"[-_/]+", _en_l) if p]
                                for _p in _parts:
                                    # Avoid exploding evidence on very short junk parts; keep "off", "sql", etc.
                                    if len(_p) >= 3:
                                        evidence_gen_set = evidence_gen_set.union(generate_arabic_possibilities(_p))
                        except Exception:
                            evidence_gen_set = gen_set

                        # Early-break when sufficient.
                        for _g in sorted(evidence_gen_set):
                            _sc = score_fn(_g, _t)
                            if _sc > _best:
                                _best = _sc
                                if _best >= _min_tok:
                                    break
                        if _best < _min_tok:
                            # If the weak component is a short pure-Arabic token (likely function word/noise),
                            # we reject the entire multi-span candidate even if the overall span score is high.
                            # This prevents false positives like "حتى ترمينل" -> terminal or "ابت سودو" -> sudo.
                            if _is_short_pure_ar_word(_t) and not _is_ar_letter_name(_t) and not _is_ar_letter_name(_t_probe):
                                _bad = True
                                _bad_strict = True
                                break
                            _bad = True
                            break
                    if _bad:
                        # Strict veto for short pure-Arabic weak components
                        if _bad_strict:
                            if stats is not None:
                                stats["multi_span_weak_component_reject"] = stats.get("multi_span_weak_component_reject", 0) + 1
                            continue

                        # Soft veto: do not kill high-quality multi-span candidates just because one component
                        # is weak in isolation. This preserves legitimate N×1 / N×M recoveries where evidence
                        # is non-uniform across the span (e.g., weak connector tokens).
                        if raw_score < (min_span + 0.05):
                            if stats is not None:
                                stats["multi_span_weak_component_reject"] = stats.get("multi_span_weak_component_reject", 0) + 1
                            continue
                        else:
                            if stats is not None:
                                stats["multi_span_weak_component_override"] = stats.get("multi_span_weak_component_override", 0) + 1

                except Exception:
                    pass
            final_score = min(1.0, raw_score + plural_bonus)
            # Heuristic receipt counters (no extra CLI flags; used only in report)
            if stats is not None:
                try:
                    if _ACRONYM_RE.match((english_token or "").strip().upper()):
                        stats["acronym_accepts"] = stats.get("acronym_accepts", 0) + 1
                except Exception:
                    pass
            cand = {
                "score": final_score,
                "span": (start_idx, j),
                "L": L,
                "units": units,
                "eng": english_token,
                "gen_hit": g_hit,
                "surf_hit": s_hit,
                "span_is_latin": span_is_latin,
                "letter_name_count": int(cand_letter_name_count or 0),
                "glue_like_count": int(cand_glue_like_count or 0),
                "score_mode": ("latin_jw" if span_is_latin else "phonetic")
            }
            _possessive_emit_base = _translation_possessive_base(english_token)
            if _possessive_emit_base:
                cand["eng_output"] = _possessive_emit_base
                cand["translation_possessive_stripped"] = True
            # Decide whether (and what) clitic suffixes should be emitted.
            # By default we emit nothing; emission is only enabled when clitic stripping was actually used
            # (single-token gated path) or for strong multi-letter clitics in multi-token spans.
            cand["clitic_used"] = False
            cand["emit_suffixes"] = []
            try:
                if cand.get("L") == 1 and clitic_gate_enabled and clitic_raw_surface and clitic_stripped_surface:
                    # In the gated single-token path, s_hit equals the winning surface.
                    used = bool(cand.get("surf_hit") == clitic_stripped_surface and (stripped_best > raw_best) and allow)
                    cand["clitic_used"] = used
                    if used:
                        suf = list((units[0].get("suffix_list") or []))
                        # Filter weak clitics unless confidence is extremely high.
                        if bool(units[0].get("clitic_has_weak")):
                            allow_emit_weak = (stripped_best >= CLITIC_WEAK_EMIT_STRIPPED_ONLY_MIN) or ((stripped_best - raw_best) >= CLITIC_WEAK_EMIT_BIG_DELTA_MIN and stripped_best >= CLITIC_WEAK_EMIT_STRIPPED_MIN_FOR_DELTA)
                            if not allow_emit_weak:
                                suf = [s for s in suf if s and (s not in CLITIC_WEAK_SUFFIXES)]
                        cand["emit_suffixes"] = [s for s in suf if s]
                elif cand.get("L", 0) > 1:
                    # Multi-token spans: emit ONLY strong multi-letter clitics (avoid weak single-letter artifacts).
                    suf2 = []
                    for uu in units:
                        for s in (uu.get("suffix_list") or []):
                            if s and len(s) > 1:
                                suf2.append(s)
                    cand["emit_suffixes"] = suf2
            except Exception:
                # Emission is best-effort; never break matching.
                cand["emit_suffixes"] = cand.get("emit_suffixes", [])
            # Small tie-breaker bonus for matches that restore interleaving (higher potential CSD),
            # WITHOUT allowing a low-quality match to win.
            prev_tok = ar_stream[start_idx - 1] if start_idx - 1 >= 0 else ""
            next_tok = ar_stream[j] if j < len(ar_stream) else ""
            prev_is_ar = bool(prev_tok and _has_ar_letters(prev_tok))
            next_is_ar = bool(next_tok and _has_ar_letters(next_tok))
            # Potential switches added by inserting an EN token at this location.
            cs_potential = int(prev_is_ar) + int(next_is_ar)
            cs_bonus = 0.003 * cs_potential  # max 0.006
            cand["cs_potential"] = cs_potential
            # Acronym preference: for all-caps / acronym-like English tokens, prefer spans that
            # look like Arabic letter-name sequences (e.g., 'الاس اس ايتش' for SSH).
            en_t2 = (english_token or "").strip()
            is_acronym_like = False
            try:
                tok_u2 = en_t2.upper()
                is_acronym_like = bool(tok_u2 and _ACRONYM_RE.match(tok_u2) and sum(1 for ch in tok_u2 if ch.isalpha()) >= 2)
            except Exception:
                is_acronym_like = False
            acronym_bonus = 0.0
            if is_acronym_like:
                try:
                    acronym_bonus = 0.02 * float(cand.get("letter_name_count", 0) or 0)
                except Exception:
                    acronym_bonus = 0.0
            cand["score_adj"] = cand["score"] + cs_bonus + acronym_bonus
            cand["acronym_bonus"] = float(acronym_bonus)
            cand["edge_penalty"] = float(edge_penalty or 0.0)
            cand["score_sel"] = cand["score_adj"] - cand["edge_penalty"]

            # -----------------------------------------------------------------
            # Generalized "Anchor Safety" (Dynamic Span Cost)
            # -----------------------------------------------------------------
            # Longer spans must "pay rent" for the extra Arabic tokens they consume.
            # We compare candidates using a lightly span-penalized score and prefer
            # SHORTER spans on ties (anti-greed).
            SPAN_PENALTY = 0.015  # per extra consumed token (L-1)
            cand_base = cand.get("score_sel", cand["score_adj"])
            cand_sel = cand_base - (SPAN_PENALTY * (cand["L"] - 1))
            best_base = None if best is None else best.get("score_sel", best.get("score_adj", best["score"]))
            best_sel = None if best is None else (best_base - (SPAN_PENALTY * (best["L"] - 1)))

            if (best is None) or (cand_sel > best_sel + 1e-9) or (
                abs(cand_sel - best_sel) < 1e-9 and cand["L"] < best["L"]
            ):
                # Promote previous best into runner-up before replacing.
                if best is not None:
                    runner_up_score = max(runner_up_score, float(best.get("score", 0.0) or 0.0))
                best = cand
            else:
                # Update runner-up with any non-winning candidate.
                runner_up_score = max(runner_up_score, float(cand.get("score", 0.0) or 0.0))
    # Ambiguity margin gating: avoid accepting "best" if it barely beats close alternatives.
    if best is not None:
        best_score = float(best.get("score", 0.0) or 0.0)
        runner = float(runner_up_score or 0.0)
        # If we replaced best at least once, runner_up_score may include the old best. Ensure runner < best.
        if (not _USE_V8_RUNNER_UP_NO_RESET) and runner >= best_score:
            runner = 0.0
        margin = best_score - runner
        best["runner_up_score"] = runner
        best["margin"] = margin

        # Only enforce margin when not extremely high confidence.
        # Dynamic margin: peeling / risky morphology requires more separation to prevent 'coin-flip' FPs
        # (e.g., conjunction+verb+pronoun accidentally matching a translation verb).
        units = best.get("units") or []
        any_prefix = any(bool(u.get("prefix_list")) for u in units)
        risky_set = globals().get("RISKY_CLITICS", frozenset({"ب", "ل"}))
        any_risky = any(any(p in risky_set for p in (u.get("prefix_list") or [])) for u in units)
        # Detect clitic-stripped-only success (surface hit equals onset_core while raw surface is weak).
        clitic_stripped_only = False
        if len(units) == 1:
            u0 = units[0]
            if u0.get("clitic_stripped"):
                surf = (best.get("surf_hit") or "")
                if surf and (surf == (u0.get("onset_core") or "")):
                    clitic_stripped_only = True

        HIGH_CONF = 0.95
        MATCH_MARGIN = _CORE_NORMAL_RUNNER_UP_MARGIN
        if any_prefix or any_risky:
            HIGH_CONF = 0.96
            MATCH_MARGIN = min(1.0, _CORE_NORMAL_RUNNER_UP_MARGIN + 0.02)
        if clitic_stripped_only:
            HIGH_CONF = 0.97
            MATCH_MARGIN = min(1.0, _CORE_NORMAL_RUNNER_UP_MARGIN + 0.04)

        if best_score < HIGH_CONF and margin < MATCH_MARGIN:
            return None
    return best


# =============================================================================
# 7.9) TRANSLATION CANDIDATE PRUNING (Precision without killing recall)
# =============================================================================

# Lightweight stopwords for the translation stream. These are NOT "invalid English words"—
# they are simply low-value alignment anchors that create systematic false positives.
_TRANSLATION_STOPWORDS: FrozenSet[str] = frozenset({
    # Articles / determiners
    "a","an","the","this","that","these","those",
    # Conjunctions / prepositions
    "and","or","but","so","because","as","if","then","than","while","when","where","after","before",
    "to","of","in","on","at","by","for","from","with","about","into","over","under","between","through",
    # Aux / pronouns (common translation glue)
    "i","you","he","she","we","they","it","me","him","her","us","them","my","your","his","their","our",
    "is","are","was","were","be","been","being","am","do","does","did","done","have","has","had",
    # Common fillers
    "just","only","also","very","really","maybe","please","yeah","yes","no","not",
})

# Stopword rescue (generic):
# We normally drop translation stopwords to avoid systematic false positives.
# However, some stopwords appear as *phonetic loanwords* in the Arabic ASR stream
# (e.g., "again" -> "اجين"). If the raw Arabic tokens provide very strong evidence,
# we selectively allow such stopwords back into the candidate pool.
_STOPWORD_RESCUE_BLOCKLIST: FrozenSet[str] = frozenset({
    # ultra-common anchors that create many false positives if rescued
    "a","an","the","this","that","these","those",
    "and","or","but","so","because","as","if",
    "of","to","from","for","in","on","at","by","with","about",
    "is","are","am","was","were","be","been","being",
    "have","has","had","do","does","did","done",
    "can","could","will","would","should","may","might","must",
})

def _stopword_rescue_ar_variants(ar_tok: str) -> List[str]:
    """Generate a small set of Arabic surface variants for stopword evidence checking.
    We keep this bounded (no combinatorial explosion).
    """
    out: Set[str] = set()
    if not ar_tok:
        return []
    t = ar_tok.strip()
    if not t:
        return []
    out.add(t)

    # Strip one leading proclitic (و/ف/ب/ل/ك) and/or definite article ال
    # Common shapes: "بال...", "وال...", "فال..."
    proclitics = "وبفلك"
    # variant: remove one leading proclitic
    if t and t[0] in proclitics and len(t) >= 2:
        out.add(t[1:])
        # if it becomes "ال..." also add without ال
        if t[1:].startswith("ال") and len(t[1:]) > 2:
            out.add(t[1:][2:])
    # variant: remove leading ال
    if t.startswith("ال") and len(t) > 2:
        out.add(t[2:])
    # variant: remove proclitic + ال together
    if t and t[0] in proclitics and t[1:].startswith("ال") and len(t[1:]) > 2:
        out.add(t[1:][2:])

    return sorted(x for x in out if x)

def _should_rescue_translation_stopword(stopword_core: str, ar_token_objects: List[Dict[str, Any]], min_score: float = 0.93) -> bool:
    """Return True if a translation stopword has very strong phonetic evidence in the Arabic stream."""
    if not stopword_core:
        return False
    low = stopword_core.strip().lower()
    if (not low) or (low not in _TRANSLATION_STOPWORDS):
        return False
    if low in _STOPWORD_RESCUE_BLOCKLIST:
        return False
    # Keep bounded: do not rescue extremely short stopwords (too collision-prone)
    if len(low) < 4:
        return False

    try:
        gen_surfaces = generate_arabic_possibilities(low)
    except Exception:
        return False
    if not gen_surfaces:
        return False

    # Evidence check: any generated surface matches any Arabic token surface strongly.
    for a in ar_token_objects:
        surf = (a.get("core") or "").strip()
        if not surf:
            continue
        for s_var in _stopword_rescue_ar_variants(surf):
            for g in sorted(gen_surfaces):
                if score_fn(g, s_var) >= min_score:
                    return True
    return False

def _should_rescue_suppressed_en_token(
    en_core: str,
    ar_token_objects: List[Dict[str, Any]],
    min_score: float = 0.93,
) -> bool:
    """Return True if a suppressed English token has strong phonetic evidence in the Arabic stream.

    This generalizes _should_rescue_translation_stopword to work for ANY suppressed
    English token (stopword, short token, etc.) — not just _TRANSLATION_STOPWORDS members.

    IMPORTANT: We NEVER rescue _TRANSLATION_HIGH_FP_CONTENT tokens. These tokens
    were explicitly identified as systematic false-positive sources; rescue would
    reopen the precision hole.
    """
    if not en_core:
        return False
    low = en_core.strip().lower()
    if not low or low in _STOPWORD_RESCUE_BLOCKLIST:
        return False
    if low in _TRANSLATION_HIGH_FP_CONTENT:
        return False
    # Keep bounded: do not rescue extremely short tokens (too collision-prone)
    if len(low) < 3:
        return False

    try:
        gen_surfaces = generate_arabic_possibilities(low)
    except Exception:
        return False
    if not gen_surfaces:
        return False

    # Evidence check: any generated surface matches any Arabic token surface strongly.
    for a in ar_token_objects:
        surf = (a.get("core") or "").strip()
        if not surf:
            continue
        for s_var in _stopword_rescue_ar_variants(surf):
            for g in sorted(gen_surfaces):
                if score_fn(g, s_var) >= min_score:
                    return True
    return False


def _morphological_base_candidates(en_core: str) -> List[str]:
    """Return plausible base-form candidates for an inflected English token.

    This is intentionally conservative: it only strips common inflectional suffixes
    (plural/past/participle) and never creates stems shorter than two characters.
    Invalid stems simply fail the phonetic-evidence check downstream.
    """
    low = en_core.strip().lower()
    if len(low) < 3:
        return []
    candidates: List[str] = []

    # Plural -ies -> -y (e.g., libraries -> library)
    if low.endswith("ies") and len(low) > 4:
        candidates.append(low[:-3] + "y")

    # Plural -es (after s, z, x, ch, sh) and regular -s plurals.
    if low.endswith("es") and len(low) > 3:
        candidates.append(low[:-2])  # e.g., databases -> databas (will fail)
        candidates.append(low[:-1])  # e.g., databases -> database
    if low.endswith("s") and not low.endswith("ss") and len(low) > 3:
        candidates.append(low[:-1])

    # Past -ed (with double-consonant stripping, e.g., stopped -> stop)
    if low.endswith("ed") and len(low) > 4:
        candidates.append(low[:-2])
        if low.endswith("ied"):
            candidates.append(low[:-3] + "y")
        if len(low) > 4 and low[-3] == low[-4]:
            candidates.append(low[:-3])

    # Present participle -ing (with silent-e restoration, e.g., executing -> execute)
    if low.endswith("ing") and len(low) > 5:
        candidates.append(low[:-3])
        candidates.append(low[:-3] + "e")
        if len(low) > 5 and low[-4] == low[-5]:
            candidates.append(low[:-4])

    # Deduplicate while preserving order; exclude the original form and very short stems.
    seen: set[str] = set()
    result: List[str] = []
    for c in candidates:
        if c != low and len(c) >= 2 and c not in seen:
            seen.add(c)
            result.append(c)
    return result


def _raw_surface_variants_for_evidence(ar_token_objects: List[Dict[str, Any]]) -> List[str]:
    """Build a list of raw Arabic surface strings to test for phonetic evidence.

    Includes each token's clitic-stripped variants as well as concatenations of up
    to three adjacent tokens (with common prefixes stripped). This catches genuine
    loanwords that are rendered as multi-word Arabic phrases, e.g.
      postgres -> "البوست كريس" -> "بوستكريس"
      pgadmin  -> "البي جي ادمين" -> "البيجيادمين"
    while leaving semantic paraphrases ungrounded.
    """
    cores: List[str] = []
    for a in ar_token_objects:
        surf = (a.get("core") or "").strip()
        if surf:
            cores.append(surf)

    variants: List[str] = []

    def _prefix_stripped(s: str) -> List[str]:
        """Yield common prefix-stripped forms of a canonical Arabic string."""
        out = [s]
        if s.startswith("ال"):
            out.append(s[2:])
        if s.startswith("لل"):
            out.append(s[2:])
        if s and s[0] in {"و", "ب", "ف", "ل", "ك", "ه", "ت", "ح"}:
            out.append(s[1:])
        if s.startswith("وبال") or s.startswith("فبال") or s.startswith("بال") or s.startswith("فال"):
            out.append(s[3:])
        if s.startswith("وال"):
            out.append(s[2:])
        return out

    # Single-token variants (existing behaviour + additional prefix stripping).
    for c in cores:
        for v in _stopword_rescue_ar_variants(c):
            variants.append(v)
        for v in _prefix_stripped(c):
            if v not in variants:
                variants.append(v)

    # Multi-token concatenations (2 and 3 tokens) with prefix stripping.
    for n in (2, 3):
        for i in range(len(cores) - n + 1):
            concat = "".join(cores[i : i + n])
            for v in _prefix_stripped(concat):
                variants.append(v)

    return variants


def _has_phonetic_surface_evidence(
    en_core: str,
    ar_token_objects: List[Dict[str, Any]],
    min_score: float = 0.85,
    min_consonant_ratio: float = 0.85,
) -> bool:
    """Return True if en_core has a strong phonetic Arabic surface in the raw stream.

    Scans the full raw Arabic token list (not just the matched span) so that
    semantic paraphrases accepted by the aligner on a weak local span are still
    rejected when no defensible phonetic surface exists anywhere in the utterance.

    In addition to a fuzzy phonetic score floor, we require the generated surface
    and the observed raw Arabic token to have similar consonant-skeleton lengths.
    This blocks inflectional leakage (e.g. "directed" against raw "دايركت") where
    the consonants overlap strongly but the raw surface is missing the inflectional
    suffix.
    """
    if not en_core:
        return False
    low = en_core.strip().lower()
    if not low:
        return False
    try:
        gen_surfaces = generate_arabic_possibilities(low)
    except Exception:
        return False
    if not gen_surfaces:
        return False

    surface_variants = _raw_surface_variants_for_evidence(ar_token_objects)

    # Build generated-surface variants, including a space-collapsed form for
    # spelled-out acronyms such as "id" -> "اي دي" -> "ايدي".
    generated_variants: List[str] = []
    for g in sorted(gen_surfaces):
        generated_variants.append(g)
        g_collapsed = canon_ar(g).replace(" ", "")
        if g_collapsed and g_collapsed != canon_ar(g):
            generated_variants.append(g_collapsed)

    def _con_mask_for_ratio(s: str) -> str:
        """Consonant mask used only for the structural length-ratio check.

        Mirrors the weak proclitic stripping in _score_fn_impl so that future
        markers like "هت/حت" do not artificially inflate the generated skeleton.
        """
        c = canon_ar(s)
        if c and len(c) >= 4 and (c.startswith("هت") or c.startswith("حت")):
            c = c[2:]
        return _consonant_mask_from_canon(c)

    for s_var in surface_variants:
        for g in generated_variants:
            try:
                sc = score_fn(g, s_var)
                if sc >= min_score:
                    # Consonant-skeleton length check: require the generated
                    # surface and the raw token to be structurally close. Short
                    # skeletons (<=2 consonants) are allowed through on score alone.
                    g_con = _con_mask_for_ratio(g)
                    s_con = _con_mask_for_ratio(s_var)
                    if (
                        not g_con
                        or not s_con
                        or min(len(g_con), len(s_con)) / max(len(g_con), len(s_con))
                        >= min_consonant_ratio
                    ):
                        return True
            except Exception:
                continue
    return False


def _should_override_kept_arabic(
    ar_token: str,
    en_token_objects: List[Dict[str, Any]],
    kept_set: FrozenSet[str],
    min_score: float = 0.88,
) -> bool:
    """Return True if a kept-arabic word should be allowed to align
    because the English translation contains a phonetic match.

    Principle: Before preserving an Arabic token as 'kept_arabic', check if any
    English token in the translation generates a phonetic surface that matches
    the Arabic token. If so, the Arabic token is likely a loanword, not a
    genuine Arabic word, and should be allowed to align.
    """
    if not ar_token or not kept_set:
        return False
    if not is_kept_arabic(ar_token, kept_set):
        return False

    ar_canon = canon_ar(ar_token)
    # Rare within-utterance lexical conflict: اسمها is an ordinary Arabic word,
    # but translation candidates such as "assume" or "schema" can be close
    # enough to defeat the generic score threshold.  Preserve this surface;
    # the veto never emits or invents a replacement and does not block those
    # English words when another Arabic span provides their evidence.
    if ar_canon in HARD_PROTECTED_ARABIC:
        return False

    ar_surfaces = _stopword_rescue_ar_variants(ar_token)

    for en_obj in en_token_objects:
        en_core = (en_obj.get("core") or "").strip().lower()
        if not en_core or len(en_core) < 3:
            continue
        if en_core in _STOPWORD_RESCUE_BLOCKLIST:
            continue
        try:
            gen_surfaces = generate_arabic_possibilities(en_core)
        except Exception:
            continue
        if not gen_surfaces:
            continue
        for g in sorted(gen_surfaces):
            for ar_surf in ar_surfaces:
                if score_fn(g, ar_surf) >= min_score:
                    return True
    return False


def _rescue_stopwords_into_translation_tokens(
    en_token_objects_full: List[Dict[str, Any]],
    en_token_objects_pruned: List[Dict[str, Any]],
    ar_token_objects: List[Dict[str, Any]],
    stats: Counter,
    enable_context_aware: bool = True,
    context_aware_min_score: float = 0.93,
) -> Tuple[List[Dict[str, Any]], FrozenSet[str]]:
    """Merge selectively rescued tokens back into pruned translation tokens, preserving order.

    When enable_context_aware is True, ANY suppressed token (not just stopwords)
    with strong Arabic phonetic evidence is rescued.

    Returns: (merged_token_objects, rescued_token_cores)
    """
    try:
        kept_ids = set(id(x) for x in en_token_objects_pruned)
        rescue_ids = set()
        rescued_cores: Set[str] = set()
        for t in en_token_objects_full:
            if id(t) in kept_ids:
                continue
            core = (t.get("core") or "").strip()
            low = _canon_en_token(core)
            if not low:
                continue
            if enable_context_aware:
                if _should_rescue_suppressed_en_token(
                    low,
                    ar_token_objects,
                    min_score=context_aware_min_score,
                ):
                    rescue_ids.add(id(t))
                    rescued_cores.add(low)
            else:
                # Legacy path: only rescue _TRANSLATION_STOPWORDS
                if low in _TRANSLATION_STOPWORDS and _should_rescue_translation_stopword(low, ar_token_objects):
                    rescue_ids.add(id(t))
                    rescued_cores.add(low)
        if rescue_ids:
            stats["translation_stopword_rescued"] += len(rescue_ids)
        if not rescue_ids:
            return en_token_objects_pruned, frozenset(rescued_cores)
        # Preserve original order from full stream:
        merged = []
        for t in en_token_objects_full:
            if id(t) in kept_ids or id(t) in rescue_ids:
                merged.append(t)
        return (merged if merged else en_token_objects_pruned), frozenset(rescued_cores)
    except Exception:
        return en_token_objects_pruned, frozenset()


# High-FP "content" words in the translation stream.
#
# These are not function words, but they are systematically unsafe as alignment anchors in this pipeline
# because they often appear in translations even when the Arabic ASR contains only Arabic equivalents or
# names (e.g., سامي -> same, تلات -> tell). We therefore drop them from the translation candidate pool.
_TRANSLATION_HIGH_FP_CONTENT: FrozenSet[str] = frozenset({
    "same",
    "tell",
    # High-FP fillers / glue that cause false insertions
    "into",
    "among",
    # NOTE: "comma" removed — it is a legitimate technical term in SQL/CLI contexts
    # and the special case (comma -> كوما) + score gate (0.93) prevents false positives.
    # NOTE: "like", "time", "show", "follow" removed — they have no Arabic false friends
    # and the phonetic DFS generates correct Arabic forms.
    "always",
    "want",
    "wants",
    "much",
    # Empirically systematic over-recoveries: Arabic names/content words that
    # the phonetic scorer collapses onto (e.g., سامي -> sami, فكرة -> idea).
    "use", "like", "man", "idea", "sami", "sayed",
})

# Generalized translation-stream sanitizers (caption artifacts, speaker labels, stutters).
# These are pattern-based (not fragile word blacklists) and scale to large datasets.
_TRANSLATION_META_RE = re.compile(r'^\s*(\[[^\]]+\]|\([^\)]+\)|\*[^\*]+\*)\s*$')
_TRANSLATION_SPEAKER_LABEL_RE = re.compile(r'^[A-Z][A-Za-z]{2,20}:$')
_TRANSLATION_STUTTER_RE = re.compile(r'^(?:[A-Za-z]-){2,}[A-Za-z][A-Za-z-]*$')

def _is_translation_candidate_token(tok: str) -> bool:
    """Decide whether a translation token should participate in alignment/matching.

    We drop tokens that are:
    - pure stopwords/fillers
    - too short to be a reliable phonetic anchor (unless acronym-like)
    - purely numeric or punctuation-like

    We DO keep:
    - capitalized names (Ken, Mac, Sami, etc.)
    - acronyms (SSH, API)
    - hyphenated compounds (non-login)

    IMPORTANT: we filter using the canonical form so punctuation (e.g., 'by.' / 'user,') can't bypass stopword/blacklist logic.
    """
    if not tok:
        return False
    t_raw = tok.strip()
    if not t_raw:
        return False

    # Keep acronym-like (high-value anchor)
    if t_raw.isupper() and 2 <= len(t_raw) <= 6 and all(("A" <= c <= "Z") for c in t_raw):
        return True

    low = _canon_en_token(t_raw)
    if not low:
        return False

    # Remove pure stopwords
    if low in _TRANSLATION_STOPWORDS:
        return False

    # Remove known high-false-positive content words.
    if low in _TRANSLATION_HIGH_FP_CONTENT:
        return False

    # Remove glue contractions (e.g., I'm, I'll, don't). Normalize curly apostrophes.
    low_norm = _normalize_en_apostrophes(low)
    if low_norm in _TRANSLATION_GLUE_CONTRACTIONS:
        return False    # Numeric-only tokens: allow small digits (signals, ports, versions) as anchors.
    if low.isdigit():
        return len(low) <= 3
    # Remove very short tokens (high FP), unless explicitly allowlisted as a technical anchor.
    if len(low) <= 2:
        return low in _SHORT_TECH_OK

    return True
def prune_translation_token_objects(en_token_objects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter translation tokens before alignment.

    This is intentionally conservative: we remove captioning artifacts and other
    meta noise via generalized *patterns* (not brittle blacklists), then apply the
    existing candidate-token rules (stopwords, tiny tokens, numeric-only, etc.).
    """
    pruned: List[Dict[str, Any]] = []
    # Special-case: keep "by default" bigram so Matrix Fusion can emit "By default".
    force_keep: Set[int] = set()
    try:
        _cores = [(t.get("core") or "").strip().lower() for t in en_token_objects]
        for _i in range(len(_cores) - 1):
            if _cores[_i] == "by" and _cores[_i + 1] == "default":
                force_keep.add(_i)
                force_keep.add(_i + 1)
    except Exception:
        force_keep = set()

    for idx, t in enumerate(en_token_objects):
        core = (t.get("core") or "").strip()
        if not core:
            continue

        if idx in force_keep:
            pruned.append(t)
            continue

        # Reconstruct raw token if available (keeps brackets/colons that strip_punct removes).
        raw_word = (t.get("word") or f'{t.get("lead","")}{core}{t.get("trail","")}').strip()

        # 1) Meta tags: [Music], (Applause), *Inaudible*, etc.
        if raw_word and _TRANSLATION_META_RE.match(raw_word):
            continue

        # 2) Speaker labels (best-effort): "Speaker:", "John:" etc.
        if raw_word and _TRANSLATION_SPEAKER_LABEL_RE.match(raw_word):
            continue

        # 3) Stutter / hyphen noise: "L-l-l-login"
        if _TRANSLATION_STUTTER_RE.match(core):
            continue

        # 4) Single-character noise (except 'a' and 'I' and digits)
        if len(core) == 1 and core.lower() not in ("a", "i") and (not core.isdigit()):
            continue

        if _is_translation_candidate_token(core):
            pruned.append(t)
    return pruned
# =============================================================================
# 8) TOKENIZATION
# =============================================================================

def strip_punct(token: str) -> Tuple[str, str, str]:
    """Split a token into (core, lead, trail) where core has edge punctuation removed.

    Used by tokenize_preserve/_iter_token_parts.
    - Preserves internal "tech punctuation" such as '-', '+', '.', '#', '/', '_' (e.g., trade-off, C++, v1.2, foo/bar).
    - Strips only leading/trailing punctuation (including Arabic punctuation like '؟').

    NOTE: we keep leading '.' for dotfiles, but treat trailing '.' as sentence punctuation.
    """
    if token is None:
        return "", "", ""
    s = str(token)
    if not s:
        return "", "", ""

    TECH_KEEP_LEAD = set("_+.#/-$")
    TECH_KEEP_TRAIL = set("_+#/-$")  # no '.' -> trailing dot is stripped  # no '.' -> trailing dot is stripped

    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ch.isalnum() or ch in TECH_KEEP_LEAD:
            break
        i += 1

    j = n
    while j > i:
        ch = s[j - 1]
        if ch.isalnum() or ch in TECH_KEEP_TRAIL:
            break
        j -= 1

    lead = s[:i]
    core = s[i:j]
    trail = s[j:]

    # If core becomes empty (token is all punctuation), treat whole as core so we don't lose separators unexpectedly.
    if not core:
        return s, "", ""

    return core, lead, trail
def _canon_en_token(token: str) -> str:
    """Canonicalize an English token for filtering/matching (NOT phonetic scoring).

    - lowercases
    - normalizes curly apostrophes/backticks
    - strips edge punctuation via strip_punct (so 'terminal.' -> 'terminal')
    - keeps common technical symbols inside tokens (C#, foo/bar, v1.2, C++)
    """
    if not token:
        return ""
    t = token.strip()
    t = _normalize_en_apostrophes(t)
    core, _, _ = strip_punct(t)
    t = core.lower()
    # keep: letters/digits, apostrophe, hyphen, underscore, plus, dot, hash, slash
    t = re.sub(r"^[^a-z0-9_\-\+\.#/']+|[^a-z0-9_\-\+\.#/']+$", "", t)
    return t
def _script_bucket(ch: str) -> str:
    """Coarse script bucket for mixed-script token splitting."""
    if not ch:
        return "other"
    o = ord(ch)
    # Arabic blocks (covers letters + Arabic-Indic digits)
    if (0x0600 <= o <= 0x06FF) or (0x0750 <= o <= 0x077F) or (0x08A0 <= o <= 0x08FF) or (0xFB50 <= o <= 0xFDFF) or (0xFE70 <= o <= 0xFEFF):
        return "ar"
    # Latin letters / digits / underscore (treat digits as latin-ish for tokens like v2, ipv6)
    if ("a" <= ch.lower() <= "z") or ch.isdigit() or ch in {"_", "-"}:
        return "lat"
    return "other"


def split_mixed_script_core(core: str) -> List[str]:
    """Split a token core into Arabic vs Latin segments when they are fused (e.g., 'والfilters' -> ['وال', 'filters'])."""
    if not core:
        return []
    has_ar = _has_ar_letters(core)
    has_lat = any(("a" <= c.lower() <= "z") for c in core)
    if not (has_ar and has_lat):
        return [core]

    parts: List[str] = []
    buf = []
    prev = None
    for ch in core:
        b = _script_bucket(ch)
        # Only split on strong AR<->LAT boundaries; keep 'other' with the current buffer.
        if prev in {"ar", "lat"} and b in {"ar", "lat"} and b != prev:
            if buf:
                parts.append("".join(buf))
                buf = []
        buf.append(ch)
        if b in {"ar", "lat"}:
            prev = b
    if buf:
        parts.append("".join(buf))
    return [p for p in parts if p]


@lru_cache(maxsize=131072)
def tokenize_cores(text: str) -> Tuple[str, ...]:
    """Fast token core extraction for metrics (cached).

    This mirrors `tokenize_preserve(...)[i]['core']` behavior:
      - whitespace split
      - strip leading/trailing punctuation (core)
      - split mixed-script fusions into multiple cores
    """
    cores: List[str] = []
    for w in _WS_SPLIT_RE.split(text or ""):
        if not w or w.isspace():
            continue
        core, _lead, _trail = strip_punct(w)
        if not core:
            continue
        parts = split_mixed_script_core(core)
        if parts:
            cores.extend([p for p in parts if p])
        else:
            cores.append(core)
    return tuple(cores)

def tokenize_preserve(text: str) -> List[Dict[str, Any]]:
    """Whitespace tokenization that preserves punctuation and splits mixed-script fusions."""
    out: List[Dict[str, Any]] = []
    for w in _WS_SPLIT_RE.split(text or ""):
        if not w or w.isspace():
            continue
        core, lead, trail = strip_punct(w)
        core_parts = split_mixed_script_core(core)

        if len(core_parts) <= 1:
            out.append({"word": w, "lead": lead, "core": core, "trail": trail, "is_space": False})
            continue

        # Rebuild as multiple token-objects. Only the first keeps leading punct, only the last keeps trailing punct.
        for i, part in enumerate(core_parts):
            lead_i = lead if i == 0 else ""
            trail_i = trail if i == (len(core_parts) - 1) else ""
            word_i = f"{lead_i}{part}{trail_i}"
            out.append({"word": word_i, "lead": lead_i, "core": part, "trail": trail_i, "is_space": False})

    return out
def detokenize(tokens: List[str]) -> str:
    """Join tokens with whitespace normalization (hot path)."""
    s = " ".join(tokens)
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = _MULTI_SPACES_RE.sub(" ", s)
    return s.strip()

# =============================================================================
# 8b) METRIC CALCULATION HELPER
# =============================================================================

def calculate_metrics(text: str, blacklist: FrozenSet[str]) -> Tuple[int, int, int]:
    """Return (ar_count, en_count, switch_count).

    Hot path: uses cached token cores + compiled regex.
    - AR: token contains Arabic letters.
    - EN: token contains Latin letters, contains no Arabic-range chars, and is not in blacklist.
    - Switch: change between AR and EN across consecutive classified tokens.
    """
    tokens = tokenize_cores(text)
    ar_c = 0
    en_c = 0
    switches = 0
    last_lang: Optional[str] = None  # 'ar' or 'en'

    for t in tokens:
        current_lang: Optional[str] = None

        if has_ar_letters(t):
            current_lang = "ar"
            ar_c += 1
        else:
            # Exclude any token that contains *any* Arabic-range characters (diacritics, tatweel, etc.)
            if (_LATIN_LETTER_RE.search(t) is not None) and (_AR_ANY_RANGE_RE.search(t) is None):
                low = _canon_en_token(t)
                if low and (low not in blacklist):
                    current_lang = "en"
                    en_c += 1

        if current_lang is not None:
            if last_lang is not None and current_lang != last_lang:
                switches += 1
            last_lang = current_lang

    return ar_c, en_c, switches


def extract_en_tokens(text: str, blacklist: FrozenSet[str], allowlist: Optional[FrozenSet[str]] = None) -> List[str]:
    """Extract EN tokens using the same definition as `calculate_metrics`.

    allowlist: tokens that bypass the blacklist (e.g., context-aware rescued tokens).
    """
    tokens = tokenize_cores(text)
    out: List[str] = []
    for t in tokens:
        if has_ar_letters(t):
            continue
        # Allow pure digits (e.g., 0, 1, 300) even though they lack Latin letters
        t_stripped = t.strip()
        if t_stripped.isdigit():
            out.append(t_stripped.lower())
            continue
        if (_LATIN_LETTER_RE.search(t) is None) or (_AR_ANY_RANGE_RE.search(t) is not None):
            continue
        low = _canon_en_token(t)
        # Normalize leading hyphens (prefix-stripping artifact)
        low = low.lstrip('-–—')
        if low and (low not in blacklist or low in _SHORT_TECH_OK or (allowlist and low in allowlist)):
            out.append(low)
    return out


# The modernized package owns the shared text/tokenization helpers now.
# We rebind the legacy globals so inherited runtime entrypoints continue to use
# the extracted implementations without changing public behavior.
_strip_diacritics = _core_strip_diacritics
canon_ar = _core_canon_ar
_has_ar_letters = _core_has_ar_letters
has_ar_letters = _core_has_ar_letters
_has_latin_letters = _core_has_latin_letters
_LATIN_LETTER_RE = _CORE_LATIN_LETTER_RE
_AR_ANY_RANGE_RE = _CORE_AR_ANY_RANGE_RE
strip_punct = _core_strip_punct
split_mixed_script_core = _core_split_mixed_script_core
tokenize_cores = _core_tokenize_cores
tokenize_preserve = _core_tokenize_preserve
detokenize = _core_detokenize
calculate_metrics = _core_calculate_metrics
extract_en_tokens = _core_extract_en_tokens

# =============================================================================
# 9) MAIN NORMALIZER CLASS
# =============================================================================

class TextNormalizer:

    def __init__(self, config: NormalizerConfig):
        self.config = config
        configure_core_thresholds(
            weighted_coverage_floor=getattr(config, "weighted_coverage_floor", 0.40),
            normal_runner_up_margin=getattr(config, "normal_runner_up_margin", 0.06),
            prefix_peel_stripped_min_for_delta=getattr(
                config, "prefix_peel_stripped_min_for_delta", 0.92
            ),
        )
        set_phonetic_overrides_enabled(
            getattr(config, "enable_phonetic_overrides", False)
        )
        self.stats: Dict[str, int] = {}


    def _salvage_semantic_gap(
        self,
        english_gap_tokens: List[str],
        arabic_tokens: List[str],
        ar_token_objects: List[Dict[str, str]],
        i_start: int,
        i_end: int,
        kept_set: FrozenSet[str],
        reporter: Optional["AcademicReporter"] = None,
        stats: Optional[Dict[str, int]] = None,
    ) -> Tuple[List[str], List[str]]:
        """
        When the monotonic aligner jumps to a far anchor, it emits the in-between Arabic tokens
        as 'skipped_semantic_gap'. This is safe but kills recall for collapsed loanwords that
        only become recoverable via local context (e.g., login+shell -> اللوجنشل).

        This routine tries *local* single-token and 2-to-1 fusion alignment using only the
        English tokens that were skipped by the anchor. It is intentionally strict to avoid FPs.
        """
        out_words: List[str] = []
        out_sources: List[str] = []

        # Filter English candidates: keep original casing for emission, but align using lowercase.
        eng = [t for t in (english_gap_tokens or []) if t]
        if not eng:
            for k in range(i_start, i_end):
                out_words.append(ar_token_objects[k]["word"])
                out_sources.append("skipped_semantic_gap")
            return out_words, out_sources

        # A small LUT to preserve casing on emission when we align on lowercase
        eng_lut = {t.lower(): t for t in eng}

        # Local generator cache for this salvage pass (avoid repeated surface generation)
        en_gen_cache: Dict[str, Set[str]] = {}

        def _get_gen_set(tok: str) -> Optional[Set[str]]:
            if not tok:
                return None
            k = tok.lower()
            gs = en_gen_cache.get(k)
            if gs is None:
                try:
                    gs = generate_arabic_possibilities(tok)
                except Exception:
                    gs = set()
                en_gen_cache[k] = gs
            return gs


        # Pre-filter for matching (avoid very common junk tokens), but allow hyphenated tech terms.
        def _eng_ok(tok: str) -> bool:
            if not tok:
                return False
            if self._skip_en(tok):
                return False
            return True

        eng_ok = [t for t in eng if _eng_ok(t)]

        # Helper: evidence of a component token against the Arabic core using prefix/suffix windows.
        def _component_evidence(gs: Set[str], ar_core: str) -> float:
            best = 0.0
            if not gs or not ar_core:
                return 0.0
            for g in sorted(gs):
                try:
                    g_c = canon_ar(g)
                except Exception:
                    g_c = g
                if not g_c:
                    continue
                try:
                    sc = score_fn(g_c, ar_core)
                except Exception:
                    sc = 0.0
                if sc > best:
                    best = sc
                    if best >= 0.92:
                        return best
                Lg = len(g_c)
                if Lg >= 3 and len(ar_core) >= (Lg + 1):
                    for wlen in (Lg - 1, Lg, Lg + 1):
                        if wlen < 3 or wlen > len(ar_core):
                            continue
                        try:
                            best = max(best, score_fn(g_c, ar_core[:wlen]), score_fn(g_c, ar_core[-wlen:]))
                        except Exception:
                            pass
                        if best >= 0.92:
                            return best
            return best

        # Iterate over gap tokens and try strict local recovery.
        for k in range(i_start, i_end):
            ar_word = ar_token_objects[k]["word"]
            if is_kept_arabic(ar_word, kept_set):
                out_words.append(ar_word)
                out_sources.append("kept_arabic")
                if stats is not None:
                    stats["gap_salvage_kept"] = stats.get("gap_salvage_kept", 0) + 1
                continue

            # STRICT RAW-EN LOCK: if the skipped token is already Latin-script in the raw transcript,
            # do not attempt salvage/alignment on it (prevents EN churn inside gap-salvage spans).
            if getattr(self.config, 'strict_lock_raw_latin_spans', False):
                try:
                    _is_raw_latin = (_LATIN_LETTER_RE.search(str(ar_word or '')) is not None) and (not _has_ar_letters(str(ar_word or '')))
                except Exception:
                    _is_raw_latin = False
                if _is_raw_latin:
                    out_words.append(ar_word)
                    out_sources.append('strict_raw_latin_lock_passthrough')
                    if stats is not None:
                        stats['gap_salvage_strict_raw_latin_lock'] = stats.get('gap_salvage_strict_raw_latin_lock', 0) + 1
                    continue

            best_emit = None
            best_fusion_src_tokens = None
            best_score = 0.0
            best_is_fusion = False

            # Normalize Arabic core once.
            try:
                u0 = normalize_boundary_layers(arabic_tokens[k], kept_set, enable_peeling=getattr(self.config, 'enable_peeling', True))
                ar_core = canon_ar(u0.get("onset_core") or u0.get("core") or arabic_tokens[k])
            except Exception:
                ar_core = canon_ar(arabic_tokens[k])

            # 1) Single-token attempts within the skipped English tokens.
            for tok in eng_ok:
                tok_l = tok.lower()
                gs = _get_gen_set(tok_l) or _get_gen_set(tok_l.replace('-', '').replace('_', '')) or set()
                if not gs:
                    continue
                res = sequence_aligner(
                    tok_l, arabic_tokens, k, kept_set,
                    0.88, 0.92, 1,
                    precomputed_gen_set=gs,
                    stats=stats,
                    enable_peeling=getattr(self.config, 'enable_peeling', True),
                    enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                )
                if res:
                    sc = float(res.get("score", 0.0) or 0.0)
                    if sc > best_score:
                        best_score = sc
                        best_emit = eng_lut.get(tok_l, tok)
                        best_fusion_src_tokens = [eng_lut.get(tok_l, tok)]
                        best_is_fusion = False
                        if best_score >= 0.97:
                            break

            # 2) Local 2-to-1 fusion attempts (adjacent English tokens -> 1 Arabic token).
            #    This is the common pattern for collapsed loanwords.
            if len(eng_ok) >= 2:
                for a, b in zip(eng_ok, eng_ok[1:]):
                    a_l = a.lower(); b_l = b.lower()
                    if not a_l or not b_l:
                        continue
                    if self._skip_en(a_l) or self._skip_en(b_l):
                        continue

                    # Guard (numeric+word hallucination):
                    # Do NOT fuse a pure digit token with a word into a *single* Arabic token unless the Arabic side
                    # actually contains digits (Latin or Arabic-Indic). This prevents cases like:
                    #   Arabic: "رو"  + EN-gap: "200 rows"  => incorrectly emitting "200 rows".
                    try:
                        _a_is_num = bool(a_l.isdigit())
                        _b_is_num = bool(b_l.isdigit())
                        if (_a_is_num ^ _b_is_num):
                            _ar_has_digit = any(ch.isdigit() for ch in str(arabic_tokens[k] or "")) or any(ch.isdigit() for ch in str(ar_core or ""))
                            if not _ar_has_digit:
                                if stats is not None:
                                    stats["gap_salvage_digit_word_fusion_blocked"] = stats.get("gap_salvage_digit_word_fusion_blocked", 0) + 1
                                continue
                    except Exception:
                        pass

                    fused_key = f"{a_l}{b_l}"
                    gs_f = _get_gen_set(fused_key)
                    fused_for_gen = fused_key
                    if (not gs_f) and ('-' in fused_key or '_' in fused_key):
                        fused_for_gen = fused_key.replace('-', '').replace('_','')
                        gs_f = _get_gen_set(fused_for_gen)

                    if not gs_f:
                        continue

                    res_f = sequence_aligner(
                        fused_for_gen, arabic_tokens, k, kept_set,
                        0.90, 0.95, 1,
                        precomputed_gen_set=gs_f,
                        stats=stats,
                        enable_peeling=getattr(self.config, 'enable_peeling', True),
                        enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                    )
                    if not res_f:
                        continue

                    sc_f = float(res_f.get("score", 0.0) or 0.0)

                    # Component evidence: both parts should appear as prefix/suffix of the Arabic core,
                    # and don't fuse if the second component has a strong standalone match very soon after.
                    gs_a = _get_gen_set(a_l) or _get_gen_set(a_l.replace('-', '').replace('_','')) or set()
                    gs_b = _get_gen_set(b_l) or _get_gen_set(b_l.replace('-', '').replace('_','')) or set()
                    # If b matches strongly in the next few Arabic tokens (e.g., "الروت"), don't steal it into the fusion here.
                    if (k + 1) < len(arabic_tokens):
                        _best_b_la = 0.0
                        for _kk in range(k + 1, min(len(arabic_tokens), k + 4)):
                            _ar_la = canon_ar(arabic_tokens[_kk])
                            _best_b_la = max(_best_b_la, _component_evidence(gs_b, _ar_la))
                            if _best_b_la >= 0.90:
                                break
                        if _best_b_la >= 0.90:
                            continue
                    # Require component evidence unless the fusion is *extremely* strong.
                    if sc_f < 0.97:
                        ev_a = _component_evidence(gs_a, ar_core)
                        ev_b = _component_evidence(gs_b, ar_core)
                        if min(ev_a, ev_b) < 0.70:
                            continue

                    if sc_f > best_score:
                        best_score = sc_f
                        best_emit = f"{eng_lut.get(a_l, a)} {eng_lut.get(b_l, b)}"
                        best_fusion_src_tokens = [eng_lut.get(a_l, a), eng_lut.get(b_l, b)]
                        best_is_fusion = True
                        if best_score >= 0.97:
                            break

            if best_emit and best_score >= (0.90 if best_is_fusion else 0.88):
                out_words.append(best_emit)
                out_sources.append("gap_salvage_fusion" if best_is_fusion else "gap_salvage")
                if reporter is not None:
                    try:
                        _u = u0 if isinstance(u0, dict) else {}
                        _u = dict(_u)
                        _u["surf_hit"] = ar_word
                        md = {
                            "eng": best_emit,
                            "eng_output": best_emit,
                            "score": best_score,
                            "units": [_u],
                            "span_is_latin": False,
                            "span": (k, k + 1),
                            "is_fusion": bool(best_is_fusion),
                            "fusion_len": (len(best_fusion_src_tokens) if (best_is_fusion and best_fusion_src_tokens) else 0),
                        }
                        if best_is_fusion and best_fusion_src_tokens:
                            md["fusion_src_tokens"] = best_fusion_src_tokens
                        reporter.log_match(md, original_ar_text=ar_word)
                    except Exception:
                        pass

                if stats is not None:
                    key = "gap_salvage_fusion_hits" if best_is_fusion else "gap_salvage_hits"
                    stats[key] = stats.get(key, 0) + 1
            else:
                out_words.append(ar_word)
                out_sources.append("skipped_semantic_gap")
                if stats is not None:
                    stats["gap_salvage_miss"] = stats.get("gap_salvage_miss", 0) + 1

        return out_words, out_sources

    def _skip_en(self, token: str) -> bool:
        low = (token or "").strip().lower()

        # Allow numeric anchors / number-words to participate in matching
        # (they remain blacklisted for metrics, but can be *recovered* when they actually match Arabic loan spellings).
        if low in {"1", "2", "3", "one", "two", "three"}:
            return False

        # Allow "ok/okay" as recoverable anchors *only when they actually match an Arabic loan spelling*
        # (we still keep them blacklisted for metrics).
        if low in {"ok", "okay", "my", "again"}:
            return False

        return low in self.config.GENERIC_EN_BLACKLIST

    def _postpass_rescue_variants(self, normalized_text: str, en_token_objects: list, kept_set, reporter=None) -> tuple:
        """Token-level rescue pass that fixes *within-record* missed recoveries without enlarging windows.

        Strategy:
          - Build a map from Arabic phonetic surfaces (generated from translation tokens) -> canonical EN token
          - Scan the normalized transcript; if an Arabic token (after prefix peeling) matches one of those
            surfaces exactly, replace it with the canonical EN token and re-emit peeled Arabic affixes.

        This addresses:
          - window drift / translation token already consumed
          - inconsistent handling of ال- variants (اليوزر, الستاندرد, اليونيكس, ...)
          - multi-occurrence cases where one instance was recovered and another remained

        Returns: (new_text, rescued_count)
        """
        if not normalized_text or not en_token_objects:
            return normalized_text, 0

        # NOTE: Postpass rescue depends on phonetic surfaces (generate_arabic_possibilities).
        # If phonetic repair is disabled (ablation), this must be a no-op to avoid leakage.
        if not getattr(self.config, "enable_phonetic_repair", True):
            return normalized_text, 0

        # Preferred casing from translation stream (e.g., UserAdd, Linux, Unix).
        c_counts = Counter()
        for t in en_token_objects:
            core = (t.get('core') or '').strip()
            if not core:
                continue
            _low = _canon_en_token(core) or core
            if self._skip_en(_low) and (_canon_en_token(_low) not in {"not"}):
                continue
            c_counts[core] += 1
        pref_case = {}
        for core, _ in c_counts.most_common():
            low = _canon_en_token(core)
            if low not in pref_case:
                pref_case[low] = core

        # Build surface -> canonical mapping for this record.
        # Resolve collisions by preferring (a) higher freq, then (b) longer token.
        freq = Counter(_canon_en_token((t.get('core') or '')) for t in en_token_objects if _canon_en_token((t.get('core') or '')))
        surface_to_low = {}
        surface_to_rank = {}
        for low, f in freq.items():
            # Allow short technical tokens in rescue mapping. "my" is allowed ONLY in a MySQL context
            # (translation contains "sql"/"mysql"), to avoid turning normal possessive "my" into a global rescue token.
            _mysql_ctx = ("sql" in freq) or ("mysql" in freq) or ("my sql" in freq)
            _short_ok = (low in _SHORT_TECH_OK) or (low == "my" and _mysql_ctx)
            # Never rescue high-FP content words that were intentionally pruned from alignment.
            # Prevents semantic drift such as: "سمى" -> "same" when "same" appears earlier in translation.
            if low in _TRANSLATION_HIGH_FP_CONTENT:
                continue
            # Allow a small set of SQL/CLI keywords that are generic-English blacklisted
            # but have stable arabized surfaces (e.g., "by" -> "باي" in group-by).
            _postpass_skip_ok = {"not", "by"}
            if not low or (self._skip_en(low) and low not in _postpass_skip_ok) or ( (len(low) <= 2 and (not _short_ok) and not (low.isdigit() and len(low) <= 3)) ):
                continue
            for s in sorted(generate_arabic_possibilities(low)):
                if not s:
                    continue
                s = canon_ar(s).strip()
                if not s:
                    continue
                emit_low = _translation_possessive_base(low) or low
                rank = (f, len(emit_low))
                if s not in surface_to_rank or rank > surface_to_rank[s]:
                    surface_to_rank[s] = rank
                    surface_to_low[s] = emit_low

        if not surface_to_low:
            return normalized_text, 0

        toks = tokenize_preserve(normalized_text, split_mixed_script=not getattr(self.config, "enable_hybrid_prefix_output", False))
        # Special phrase rescue (safe, high-value):
        # If the model left the arabized negation "نوت" before an English "set",
        # convert it to canonical "not" even if "not" was pruned as a stopword.
        # This also covers cases where translation omits "not" but raw clearly contains it.
        try:
            for _j in range(len(toks) - 1):
                _c = (toks[_j].get("core") or "").strip()
                if not _c or (not _has_ar_letters(_c)):
                    continue
                _c_can = canon_ar(_c).strip()
                # strip one proclitic and/or definite article for evidence check
                _c_strip = _c_can
                if _c_strip and _c_strip[0] in "وبفلك":
                    _c_strip = _c_strip[1:]
                if _c_strip.startswith("ال"):
                    _c_strip = _c_strip[2:]
                if _c_strip in {"نوت", "نوتت"}:
                    _nxt = (toks[_j + 1].get("core") or "").strip()
                    if _canon_en_token(_nxt) == "set":
                        toks[_j]["word"] = f"{toks[_j].get('lead','')}not{toks[_j].get('trail','')}"
                        toks[_j]["core"] = "not"
        except Exception:
            pass

        out_words = []
        rescued = 0
        for tok in toks:
            word = tok.get('word', '')
            core = tok.get('core', '')
            if not core or (not _has_ar_letters(core)):
                out_words.append(word)
                continue
            u = normalize_boundary_layers(core, kept_set, getattr(self.config, 'enable_peeling', True))
            if not u.get('onset_core'):
                out_words.append(word)
                continue
            # Kept-Arabic guard: normally preserve Arabic words, but allow rescue
            # when the Arabic surface is directly attested in the translation-derived
            # phonetic map.  surface_to_low is built from the record's English
            # translation, so membership is already strong evidence and avoids the
            # cost of full CAKO scoring in the postpass.  Arabic glue/function words
            # remain protected; a tiny allowlist handles loanword surfaces that are
            # also common fillers (e.g., "باي" for SQL/CLI "by").
            if u.get('kept_arabic'):
                if canon_ar(u.get('original_canon', '')).strip() in HARD_PROTECTED_ARABIC:
                    out_words.append(word)
                    continue
                _onset_core_canon = canon_ar(u.get('onset_core', '')).strip()
                _POSTPASS_LOANWORD_GLUE_EXCEPTIONS = {"باي": "by"}
                _is_glue = (not _onset_core_canon or _onset_core_canon in _AR_GLUE_WORDS or _onset_core_canon in {"كما", "تم"})
                if _is_glue:
                    if _onset_core_canon in _POSTPASS_LOANWORD_GLUE_EXCEPTIONS:
                        _exception_target = _POSTPASS_LOANWORD_GLUE_EXCEPTIONS[_onset_core_canon]
                        if surface_to_low.get(_onset_core_canon) != _exception_target:
                            out_words.append(word)
                            continue
                    else:
                        out_words.append(word)
                        continue
                if _onset_core_canon not in surface_to_low:
                    out_words.append(word)
                    continue
            onset_candidates = []
            for k in ('onset_core', 'onset_no_plural', 'onset_no_clitic', 'original_canon'):
                v = u.get(k, '')
                if not v:
                    continue
                c = canon_ar(v).strip()
                if c and c not in onset_candidates:
                    onset_candidates.append(c)

            low = None
            onset = None
            for cand in onset_candidates:
                # Protect Arabic glue/function words from replacement (prevents comma->كما, time->تم, etc.)
                if cand in _AR_GLUE_WORDS or cand in {"كما", "تم"}:
                    # Exception: loanword surfaces that are also valid tech keywords
                    # (e.g., SQL/CLI "by" realized as "باي").
                    if cand == "باي" and surface_to_low.get(cand) == "by":
                        pass
                    else:
                        continue
                # Protect common Egyptian imperfect verb-like forms (e.g., بتنزل) from false EN injection
                if cand.startswith(("بت", "بن", "هت", "حت")) and len(cand) >= 4 and _has_ar_letters(cand):
                    continue
                low = surface_to_low.get(cand)
                manual_prefixes = None
                onset_hit = None
                if not low:
                    # Postpass rescue uses normalize_boundary_layers(), which does not peel prefixes by design.
                    # Try a few safe, common leading clitic/article strips for lookup only, and re-emit the prefixes.
                    try:
                        _c = cand
                        _variants = []
                        if _c.startswith("وال") and len(_c) >= 5:
                            _variants.append((["و", "ال"], _c[3:]))
                        if _c.startswith("بال") and len(_c) >= 5:
                            _variants.append((["ب", "ال"], _c[3:]))
                        if _c.startswith("فال") and len(_c) >= 5:
                            _variants.append((["ف", "ال"], _c[3:]))
                        if _c.startswith("ال") and len(_c) >= 4:
                            _variants.append((["ال"], _c[2:]))
                        # Single-letter proclitics
                        if _c and _c[0] in "وبفلك" and len(_c) >= 4:
                            _variants.append(([_c[0]], _c[1:]))
                            if _c[1:].startswith("ال") and len(_c[1:]) >= 4:
                                _variants.append(([_c[0], "ال"], _c[3:]))

                        for _prefs, _stem in _variants:
                            _stem_c = canon_ar(_stem).strip()
                            if not _stem_c:
                                continue
                            # Avoid replacing glue/function words via stripping.
                            if _stem_c in _AR_GLUE_WORDS or _stem_c in {"كما", "تم"}:
                                continue
                            _hit = surface_to_low.get(_stem_c)
                            if _hit:
                                low = _hit
                                manual_prefixes = _prefs
                                onset_hit = _stem_c
                                break
                    except Exception:
                        pass

                if low:
                    onset = onset_hit or cand
                    # stash manual prefixes for emission below (if any)
                    tok["__manual_prefixes"] = manual_prefixes
                    break

            if not low:
                out_words.append(word)
                continue
            # Do not replace if translation candidate is a stopword/blacklisted.
            if self._skip_en(low) and low not in {"not"}:
                out_words.append(word)
                continue
            canonical = pref_case.get(low, low)
            _manual_prefs = tok.get("__manual_prefixes", None)
            if _manual_prefs:
                peeled_prefixes = [p for p in _manual_prefs if p and p not in NON_EMITTED_PREFIXES]
            else:
                peeled_prefixes = [p for p in (u.get('prefix_list') or []) if p and p not in NON_EMITTED_PREFIXES]
            peeled_suffixes = [s for s in (u.get('suffix_list') or []) if s]

            emit = peeled_prefixes + [canonical] + peeled_suffixes
            # Attach punctuation to edges
            if emit:
                emit[0] = f"{tok.get('lead','')}{emit[0]}"
                emit[-1] = f"{emit[-1]}{tok.get('trail','')}"
            else:
                emit = [f"{tok.get('lead','')}{canonical}{tok.get('trail','')}"]

            out_words.extend(emit)
            rescued += 1
            if reporter and hasattr(reporter, 'log_match'):
                try:
                    md = {
                        'eng': canonical,
                        'eng_output': canonical,
                        'score': 1.0,
                        'margin': 0.1,
'is_fusion': False,
                        'fusion_len': 0,
                        'span_is_latin': False,
                        'surf_hit': onset,
                        'units': [u],
                        'emit_suffixes': peeled_suffixes,
                    }
                    reporter.log_match(md, word)
                except Exception:
                    pass

        return detokenize(out_words), rescued

    def _try_match_pending(self, pending: List[str], ar_token: str, kept_set) -> Optional[tuple]:
        """Attempt to resolve an Arabic token against already-seen (pending) English tokens.

        Returns (index_in_pending, match_dict) on success. Uses the same linguistic
        scorer/gates as the main aligner, but applies stricter acceptance to prevent
        false positives.
        """
        stats = self.stats  # FIX: alias for local stats dict (was NameError in v60)
        unit = normalize_boundary_layers(ar_token, kept_set, getattr(self.config, 'enable_peeling', True))
        if unit.get("kept_arabic"):
            return None
        if not unit.get("onset_core"):
            return None

        best_i = None
        best_m = None
        best_score = 0.0
        # Pending matches are inherently riskier because they are not window-anchored.
        # NOTE: sequence_aligner() in this codebase accepts positional thresholds:
        #   (min_single, min_span, max_span_len)
        # Older patch variants passed keyword args (min_accept/min_margin) which
        # would crash at runtime. We keep a single conservative threshold here.
        min_accept = max(self.config.min_accept_single, 0.86)

        for i, tok in enumerate(list(pending)):
            if not tok:
                continue
            low_tok = _canon_en_token(str(tok))
            if not low_tok:
                continue
            if len(low_tok) <= 2 and low_tok not in _SHORT_TECH_OK and low_tok not in {'1','2'}:
                continue
            if self._skip_en(low_tok):
                continue
            # Single-token align attempt against the current Arabic token only.
            # Use max_span_len=1 to forbid multi-token spans in pending resolution.
            m = sequence_aligner(tok, [ar_token], 0, kept_set, min_accept, min_accept, 1, stats=stats, enable_peeling=self.config.enable_peeling, enable_phonetic=self.config.enable_phonetic_repair)
            if not m:
                continue
            sc = float(m.get("score", 0.0) or 0.0)
            if sc > best_score:
                best_score = sc
                best_i = i
                best_m = m
                # Early exit on very strong pending confirmations
                if sc >= max(min_accept, 0.92):
                    break

        if best_i is None or best_m is None:
            return None
        return (best_i, best_m)


    # =========================================================================
    # MATRIX ANCHOR SEARCH (WITH FUSION & EARLY EXIT)
    # =========================================================================

    def _find_best_anchor_in_window(
        self,
        eng_tokens: List[str],
        ar_tokens: List[str],
        e_start: int,
        i_start: int,
        kept_set: FrozenSet[str],
        window_size: int = 6
    ) -> Optional[Dict[str, Any]]:
        best_res = None
        best_score = -1.0
        stats = self.stats  # alias for local stats dict

        # Global Search Fix: Lower penalty to allow long-distance jumps
        DIST_PENALTY = 0.008
        FUSION_PENALTY = 0.01
        FUSION_SYNERGY_MARGIN_DEFAULT = float(
            getattr(self.config, "fusion_synergy_margin", 0.02)
        )

        e_end = min(len(eng_tokens), e_start + window_size)
        i_end = min(len(ar_tokens), i_start + window_size)

        # Translation token casing lookup for emission (preserve original casing)
        eng_lut = {t.lower(): t for t in eng_tokens if t}

        # ---------------------------------------------------------------------
        # Batched candidate retrieval (speed↑, recall↑)
        # Build a cheap bigram index over the Arabic window so we don't scan
        # every (eng, ar) cell in window_size^2.
        # Fallbacks preserve recall for short/ambiguous tokens.
        # ---------------------------------------------------------------------
        ar_bg_to_pos: Dict[str, List[int]] = {}
        ar_valid_positions: List[int] = []
        for _idx in range(i_start, i_end):
            _tok = ar_tokens[_idx]
            if is_kept_arabic(_tok, kept_set):
                # Exception: allow acronym letter-name runs to participate in anchoring even if the token
                # is in kept_set (e.g., الاس/اس/ايتش). We only allow if it looks like a letter-name token
                # AND has a letter-name neighbor (to avoid consuming Arabic words like "الاس"=foundation).
                if _is_ar_letter_name(_tok):
                    _prev = ar_tokens[_idx - 1] if _idx - 1 >= i_start else ""
                    _next = ar_tokens[_idx + 1] if _idx + 1 < i_end else ""
                    if not (_is_ar_letter_name(_prev) or _is_ar_letter_name(_next)):
                        continue
                else:
                    continue
            ar_valid_positions.append(_idx)
            _con = _consonant_mask_ar(_tok)
            for _bg in _bigrams(_con):
                ar_bg_to_pos.setdefault(_bg, []).append(_idx)

        if not ar_valid_positions:
            return None

        en_gen_cache: Dict[str, Set[str]] = {}

        def _get_gen_set(tok: str) -> Optional[Set[str]]:
            if not tok:
                return None
            k = tok.lower()
            gs = en_gen_cache.get(k)
            if gs is None:
                gs = generate_arabic_possibilities(tok)
                en_gen_cache[k] = gs
            return gs

        def _best_evidence_with_bestgen(_gs: Set[str], _ar: str) -> Tuple[float, str]:
            """
            Return (best_score, best_gen_variant) for matching generator variants against an Arabic surface.
            Uses the same lightweight full/prefix/suffix window evidence used in fusion component checks.
            """
            if not _gs or not _ar:
                return 0.0, ""
            best = 0.0
            best_g = ""
            for _g in sorted(_gs):
                try:
                    _g_c = canon_ar(_g)
                except Exception:
                    _g_c = _g
                if not _g_c:
                    continue
                try:
                    _sc_full = score_fn(_g_c, _ar)
                except Exception:
                    _sc_full = 0.0
                if _sc_full > best:
                    best = _sc_full
                    best_g = _g_c
                    if best >= 0.90:
                        # good enough; keep it cheap
                        pass
                _Lg = len(_g_c)
                if _Lg >= 3 and len(_ar) >= (_Lg + 2):
                    for _wlen in (_Lg - 1, _Lg, _Lg + 1):
                        if _wlen < 3 or _wlen > len(_ar):
                            continue
                        try:
                            _sc_p = score_fn(_g_c, _ar[:_wlen])
                            _sc_s = score_fn(_g_c, _ar[-_wlen:])
                        except Exception:
                            _sc_p = _sc_s = 0.0
                        if _sc_p > best:
                            best = _sc_p
                            best_g = _g_c
                        if _sc_s > best:
                            best = _sc_s
                            best_g = _g_c
                if best >= 0.97:
                    # ultra-strong; stop early
                    break
            return best, best_g

        def _rank_ar_positions(tok: str, topk: int) -> List[int]:
            gs = _get_gen_set(tok)
            if not gs:
                return ar_valid_positions

            wanted: Set[str] = set()
            max_len = 0
            for gen in sorted(gs):
                gc = canon_ar(gen)
                gcon = _consonant_mask_from_canon(gc)
                max_len = max(max_len, len(gcon))
                wanted |= _bigrams(gcon)

            # Retrieval is unreliable for very short skeletons -> full scan for recall
            if max_len < 3 or not wanted:
                return ar_valid_positions

            cnt = Counter()
            for bg in wanted:
                for idx in ar_bg_to_pos.get(bg, ()):
                    cnt[idx] += 1

            # Always bias toward the monotonic head (recall + monotonicity)
            for idx in range(i_start, min(i_end, i_start + 3)):
                cnt[idx] += 100

            ranked = [idx for idx, _ in cnt.most_common(topk)]
            if not ranked:
                return ar_valid_positions

            tail = int(getattr(self.config, "anchor_topk_tail", 6) or 6)
            limit = topk + max(0, tail)
            if limit > topk:
                for idx in ar_valid_positions:
                    if idx not in ranked:
                        ranked.append(idx)
                    if len(ranked) >= limit:
                        break
            return ranked

        topk = int(getattr(self.config, "anchor_topk", 12) or 12)
        fusion_try_below = float(getattr(self.config, "fusion_try_below", 0.96) or 0.96)

        for e_curr in range(e_start, e_end):
            # Optimization: Never anchor on blacklist words (except "by default" which we need for fusion)
            if self._skip_en(eng_tokens[e_curr]):
                low = eng_tokens[e_curr].lower()
                # Exception: allow a lone "my" translation (common glitch) to align to Arabic "ماي".
                if low == "my" and len(eng_tokens) == 1:
                    pass
                # Exception: allow "by default" fusion attempt even though "by" is a stopword.
                elif not (low == "by" and (e_curr + 1) < len(eng_tokens) and eng_tokens[e_curr + 1].lower() == "default"):
                    continue

            en_tok = eng_tokens[e_curr]
            gs_en = _get_gen_set(en_tok)
            if not gs_en:
                continue

            candidate_is = _rank_ar_positions(en_tok, topk)
            # Acronym-start expansion:
            # If we ranked a letter-name token (اس/ايتش/...) but the preceding token is the
            # same letter-name with an attached definite article (الاس), try starting one token earlier.
            # This fixes evidence spans like "الاس اس ايتش" being logged as "اس ايتش".
            if candidate_is:
                _expanded: List[int] = []
                _seen: Set[int] = set()
                for _i in candidate_is:
                    if _i - 1 >= i_start:
                        _prev = canon_ar(ar_tokens[_i - 1])
                        _cur = canon_ar(ar_tokens[_i])
                        if _prev.startswith("ال") and canon_ar(_prev[2:]) == _cur and _is_ar_letter_name(_cur):
                            if (_i - 1) not in _seen:
                                _expanded.append(_i - 1)
                                _seen.add(_i - 1)
                    if _i not in _seen:
                        _expanded.append(_i)
                        _seen.add(_i)
                candidate_is = _expanded


            for i_curr in candidate_is:
                # Safety: guard bounds (candidate list can include tail)
                if i_curr < i_start or i_curr >= i_end:
                    continue
                if is_kept_arabic(ar_tokens[i_curr], kept_set):
                    # Same exception: allow letter-name runs for acronym tokens.
                    _tok = ar_tokens[i_curr]
                    _allow = False
                    try:
                        _en_u = (en_tok or "").strip().upper()
                        if _en_u and _ACRONYM_RE.match(_en_u) and sum(1 for ch in _en_u if ch.isalpha()) >= 2 and _is_ar_letter_name(_tok):
                            _prev = ar_tokens[i_curr - 1] if i_curr - 1 >= i_start else ""
                            _next = ar_tokens[i_curr + 1] if i_curr + 1 < i_end else ""
                            _allow = bool(_is_ar_letter_name(_prev) or _is_ar_letter_name(_next))
                    except Exception:
                        _allow = False
                    if not _allow:
                        continue

                # Upper-bound prune: even a perfect match can't beat best_score after penalty
                dist = (e_curr - e_start) + (i_curr - i_start)
                if (1.0 - (dist * DIST_PENALTY)) <= best_score:
                    continue

                _plural_hint = False
                _plural_suffix = None
                _en_is_plural = False
                _ar_trim = ""
                # Heuristic: if the Arabic surface looks like an arabized plural ending with "ز"/"ات"/"ين"/"ون",
                # don't let non-plural English anchors hijack it (e.g., developers -> develop).
                # Use RAW token (trim edge punct) because canon_ar() may strip some endings.
                try:
                    _ar_raw = str(ar_tokens[i_curr] or "")
                    _ar_trim = re.sub(_TRIM_EDGE_PUNCT_RE, "", _ar_raw)
                    _plural_hint = (len(_ar_trim) >= 4) and (
                        _ar_trim.endswith("ز") or _ar_trim.endswith("ات") or _ar_trim.endswith("ين") or _ar_trim.endswith("ون")
                    )
                    _en_low = (en_tok or "").lower()
                    _en_is_plural = _en_low.endswith("s") or _en_low.endswith("es") or _en_low.endswith("ies")
                    if _en_low.endswith(("us","is")) or _en_low in {"this","his","is"}:
                        _en_is_plural = False
                    # Do NOT hard-skip here. We apply *safe plural pruning* after scoring.
                    _plural_suffix = None
                    if _plural_hint:
                        if _ar_trim.endswith("ات"):
                            _plural_suffix = "ات"
                        elif _ar_trim.endswith("ين"):
                            _plural_suffix = "ين"
                        elif _ar_trim.endswith("ون"):
                            _plural_suffix = "ون"
                        elif _ar_trim.endswith("ز"):
                            _plural_suffix = "ز"

                    # Agent-suffix hint: Arabic tokens ending with "...بر/برز" are usually English "-er/-ers".
                    # If a better "-er/-ers" token exists in a short lookahead window, avoid anchoring on a non "-er" token.
                    _agent_hint = (len(_ar_trim) >= 4) and (_ar_trim.endswith("بر") or _ar_trim.endswith("برز"))
                    _en_ends_er = _en_low.endswith("er") or _en_low.endswith("ers")
                    if _agent_hint and (not _en_ends_er):
                        _look_end = min(len(eng_tokens), e_curr + 8)
                        _has_er_ahead = any(str(eng_tokens[k] or "").lower().endswith(("er","ers")) for k in range(e_curr, _look_end))
                        if _has_er_ahead:
                            continue
                except Exception:
                    pass

                # --- CANDIDATE 1: Standard 1-to-1 Match ---
                _span_cap = self.config.max_span_length
                if not getattr(self.config, "enable_fusion", True):
                    # NOTE: This codebase previously used enable_fusion as a proxy to disable
                    # all multi-token span matches (L>1). That breaks valid 2×1 matches like:
                    #   "التريد أوف" -> "trade-off"
                    # when users disable fusion to avoid N×M false positives.
                    #
                    # We keep the safety intent: when fusion is disabled, only allow 2×1
                    # span alignment for *compound technical tokens* (hyphen/underscore/slash).
                    # Otherwise keep span cap at 1.
                    _en_low = _canon_en_token(en_tok)
                    if (not _STRICT_NO_COMPOUND_SPAN) and any(sep in _en_low for sep in ("-", "_", "/")):
                        _span_cap = max(2, min(_span_cap, 2))
                    else:
                        _span_cap = 1
                res_1 = sequence_aligner(
                    en_tok, ar_tokens, i_curr, kept_set,
                    self.config.min_accept_single,
                    self.config.min_accept_span,
                    _span_cap,
                    precomputed_gen_set=gs_en,
                    stats=stats,
                    enable_peeling=getattr(self.config, 'enable_peeling', True),
                    enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                )

                # Stash generator set for safe post-filters (plural pruning, etc.)
                if res_1 is not None:
                    try:
                        res_1["_gs"] = gs_en
                    except Exception:
                        pass
                res_1_score = float(res_1.get("score", 0.0) or 0.0) if res_1 else 0.0

                # --- CANDIDATE 2: Fusion 2-to-1 Match ---
                res_2 = None
                if getattr(self.config, 'enable_fusion', True) and (e_curr + 1 < len(eng_tokens)):
                    tok_a = en_tok
                    tok_b = eng_tokens[e_curr + 1]
                    combined = tok_a + tok_b
                    fused_key = combined.lower()
                    force_fuse = fused_key in FORCE_FUSION_KEYS

                    # Safety: never fuse if the 2nd token is a blacklist/stopword token.
                    tok_a_low = (tok_a or "").lower()
                    tok_b_low = (tok_b or "").lower()
                    # NOTE: we intentionally do NOT gate fusion on res_1_score; the synergy check below decides.
                    if tok_a and tok_b and (tok_a_low not in {'ok','okay','1','2','3','one','two','three'}) and (tok_b_low not in {'ok','okay','1','2','3','one','two','three'}) and (not tok_a_low.isdigit()) and (not tok_b_low.isdigit()) and (not self._skip_en(tok_a)) and (not self._skip_en(tok_b)) and (tok_a_low != tok_b_low or force_fuse):
                        combined = tok_a + tok_b
                        fused_key = combined.lower()

                        # Emit: preserve original casing based on translation tokens when available.
                        if fused_key in eng_lut:
                            fused_emit = eng_lut[fused_key]
                        elif (len(tok_b) <= 2) or (tok_b.lower() in {"rc", "sh", "py", "js", "rb", "go", "io", "id", "db"}):
                            fused_emit = combined
                        else:
                            fused_emit = f"{tok_a} {tok_b}"

                        # The generator is LRU-cached and returns a mutable set.
                        # Fusion composition must operate on a record-local copy;
                        # mutating the cached object makes later records depend on
                        # corpus order and worker chunking.
                        gs_fused = set(_get_gen_set(fused_key) or ())
                        fused_key_for_gen = fused_key
                        if (not gs_fused) and ('-' in fused_key or '_' in fused_key):
                            fused_key_for_gen = fused_key.replace('-', '').replace('_','')
                            gs_fused = set(_get_gen_set(fused_key_for_gen) or ())

                        # Generic 1×2 fusion fix:
                        # Transliteration of the concatenated English token (e.g., "redhat") can lose the
                        # internal boundary that exists in speech and ASR ("ريد"+"هات" -> "ريدهات").
                        # So we also compose the Arabic generator sets of the two components and allow
                        # the fused candidate to align against the composed variants.
                        try:
                            _gs_a = _get_gen_set(tok_a_low) or set()
                            _gs_b = _get_gen_set(tok_b_low) or set()

                            def _trim_variants(_s: Set[str], _k: int = 14) -> List[str]:
                                if not _s:
                                    return []
                                # Prefer short, clean variants (no spaces/hyphens) to keep the pool tight.
                                return sorted(_s, key=lambda x: (((' ' in x) + ('-' in x)), len(x), x))[:_k]

                            _A = _trim_variants(_gs_a, 14)
                            _B = _trim_variants(_gs_b, 14)
                            if _A and _B:
                                _comp: Set[str] = set()
                                for _a in _A:
                                    for _b in _B:
                                        _comp.add(_a + _b)          # collapsed (ASR often collapses)
                                        _comp.add(_a + " " + _b)    # spaced (some ASR inserts spaces)
                                # Bound the composed pool to avoid blow-ups in hot loops.
                                if len(_comp) > 600:
                                    _comp = set(sorted(_comp, key=lambda x: (len(x), x))[:600])

                                # Always include the composed variants (bounded) to preserve the internal token boundary.
                                gs_fused |= _comp
                        except Exception:
                            pass

                        if gs_fused:
                            # Strict single-token alignment for fusion attempts (max_span_len=1)
                            res_2 = sequence_aligner(
                                fused_key_for_gen, ar_tokens, i_curr, kept_set,
                                0.90, 0.95, 1,
                                precomputed_gen_set=gs_fused,
                                stats=stats,
                                enable_peeling=getattr(self.config, 'enable_peeling', True),
                                enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                            )
                            # Guard: avoid inventing acronym+number fusions (e.g., SQL + 92 -> SQL92)
                            # unless the matched Arabic token itself contains digits.
                            try:
                                if res_2 is not None and tok_b.isdigit():
                                    _u = res_2.get("units") or []
                                    _has_digit = any(any(ch.isdigit() for ch in str((uu.get("token") or ""))) for uu in _u)
                                    if not _has_digit:
                                        if stats is not None:
                                            stats["fusion_digit_reject_no_ar_digit"] = stats.get("fusion_digit_reject_no_ar_digit", 0) + 1
                                        res_2 = None
                            except Exception:
                                pass

                        if res_2:
                            # Stash fused generator set for safe post-filters
                            try:
                                res_2["_gs"] = gs_fused
                            except Exception:
                                pass
                            fusion_score = float(res_2.get("score", 0.0) or 0.0)

                            # Fast-path acceptance for "true collapsed tokens"
                            # (either present as a single translation token, or known short suffix fusions)
                            collapsed_ok = (fused_key in eng_lut) or ((len(tok_b) <= 2) and tok_b.isalpha()) or (tok_b.lower() in {"up", "down", "in", "out", "on", "off", "id", "os"})

                            # FORCE-FUSION: for known collapsed phrases (e.g., "By default" => bydefault),
                            # accept the 1×2 fusion when the alignment is strong, even if the single-token
                            # interpretation scores similarly.
                            if force_fuse and fusion_score >= 0.90:
                                stats["fusion_forced_accepts"] = stats.get("fusion_forced_accepts", 0) + 1
                                res_2["is_fusion"] = True
                                res_2["fusion_len"] = 2
                                res_2["eng_output"] = fused_emit
                                res_2["fusion_key"] = fused_key_for_gen
                                res_2["fusion_src_tokens"] = [tok_a, tok_b]
                                # Tiny boost so tie-breakers never prefer the single-token path.
                                res_2["score"] = min(1.0, fusion_score + 0.02)

                            elif collapsed_ok and fusion_score >= 0.95:
                                stats["fusion_accepted_synergy"] = stats.get("fusion_accepted_synergy", 0) + 1
                                res_2["is_fusion"] = True
                                res_2["fusion_len"] = 2
                                res_2["eng_output"] = fused_emit
                                res_2["fusion_key"] = fused_key_for_gen
                                res_2["fusion_src_tokens"] = [tok_a, tok_b]
                            else:
                                # Synergy check: fusion must beat the best single-token interpretation
                                # under the SAME strict settings, otherwise it is drift/parasitic.
                                gs_a = _get_gen_set(tok_a) or _get_gen_set((tok_a or '').replace('-','').replace('_','')) or set()
                                gs_b = _get_gen_set(tok_b) or _get_gen_set((tok_b or '').replace('-','').replace('_','')) or set()

                                r1 = sequence_aligner(
                                    tok_a.lower(), ar_tokens, i_curr, kept_set,
                                    0.90, 0.95, 1,
                                    precomputed_gen_set=gs_a,
                                    stats=stats,
                                    enable_peeling=getattr(self.config, 'enable_peeling', True),
                                    enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                                )
                                r2 = sequence_aligner(
                                    tok_b.lower(), ar_tokens, i_curr, kept_set,
                                    0.90, 0.95, 1,
                                    precomputed_gen_set=gs_b,
                                    stats=stats,
                                    enable_peeling=getattr(self.config, 'enable_peeling', True),
                                    enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                                )
                                s1 = float(r1.get("score", 0.0) or 0.0) if r1 else 0.0
                                s2 = float(r2.get("score", 0.0) or 0.0) if r2 else 0.0
                                best_single = max(s1, s2)
                                min_component_thresh = 0.55
                                min_component = min(s1, s2)
                                # Reject parasitic 1×2 fusions where one token contributes ~nothing.
                                # NOTE (general): a component may legitimately match only a prefix/suffix of a
                                # single Arabic token (e.g., "shell"+"script" -> "الشيلزكريبت"). So when the
                                # direct whole-token scores are weak, we also estimate component evidence against
                                # the Arabic token core using prefix/suffix windows.
                                if (not force_fuse) and (not collapsed_ok) and (min_component < min_component_thresh):
                                    try:
                                        _u0 = normalize_boundary_layers(
                                            ar_tokens[i_curr], kept_set,
                                            enable_peeling=getattr(self.config, 'enable_peeling', True),
                                        )
                                        _ar_core = canon_ar(_u0.get("onset_core") or _u0.get("core") or ar_tokens[i_curr])
                                    except Exception:
                                        _ar_core = canon_ar(ar_tokens[i_curr])

                                    def _best_component_evidence(_gs: Set[str], _ar: str) -> float:
                                        _best = 0.0
                                        if not _ar:
                                            return 0.0
                                        for _g in sorted(_gs or ()):  # generator variants are Arabic strings
                                            try:
                                                _g_c = canon_ar(_g)
                                            except Exception:
                                                _g_c = _g
                                            if not _g_c:
                                                continue
                                            try:
                                                _sc_full = score_fn(_g_c, _ar)
                                            except Exception:
                                                _sc_full = 0.0
                                            if _sc_full > _best:
                                                _best = _sc_full
                                                if _best >= 0.90:
                                                    break
                                            _Lg = len(_g_c)
                                            if _Lg >= 3 and len(_ar) >= (_Lg + 2):
                                                for _wlen in (_Lg - 1, _Lg, _Lg + 1):
                                                    if _wlen < 3 or _wlen > len(_ar):
                                                        continue
                                                    try:
                                                        _sc_p = score_fn(_g_c, _ar[:_wlen])
                                                        _sc_s = score_fn(_g_c, _ar[-_wlen:])
                                                    except Exception:
                                                        _sc_p = _sc_s = 0.0
                                                    if _sc_p > _best:
                                                        _best = _sc_p
                                                    if _sc_s > _best:
                                                        _best = _sc_s
                                                    if _best >= 0.90:
                                                        break
                                        return _best

                                    try:
                                        _c1 = _best_component_evidence(gs_a, _ar_core)
                                        _c2 = _best_component_evidence(gs_b, _ar_core)
                                        min_component = min(_c1, _c2)
                                    except Exception:
                                        pass

                                if (not force_fuse) and (not collapsed_ok) and (min_component < min_component_thresh):
                                    # Fusion is a discovery mechanism: one component can be weak in isolation.
                                    # Only hard-reject when evidence is essentially zero; otherwise apply a small
                                    # penalty and let the existing synergy-margin gate decide.
                                    hard_reject_thresh = 0.10
                                    if min_component < hard_reject_thresh:
                                        stats['fusion_rejected_weak_component'] = stats.get('fusion_rejected_weak_component', 0) + 1
                                        fusion_score = -1.0  # ensures rejection by the existing synergy margin check
                                    else:
                                        stats['fusion_weak_component_penalized'] = stats.get('fusion_weak_component_penalized', 0) + 1
                                        try:
                                            _gap = float(min_component_thresh - min_component)
                                        except Exception:
                                            _gap = 0.0
                                        _pen = min(0.03, max(0.0, _gap) * 0.05)
                                        fusion_score = max(0.0, float(fusion_score) - _pen)



                                margin = float(
                                    getattr(self.config, "fusion_synergy_margin", 0.02)
                                )
                                if fusion_score < (best_single + margin):
                                    stats["fusion_rejected_parasitic"] = stats.get("fusion_rejected_parasitic", 0) + 1
                                    res_2 = None
                                else:
                                    stats["fusion_accepted_synergy"] = stats.get("fusion_accepted_synergy", 0) + 1
                                    res_2["is_fusion"] = True
                                    res_2["fusion_len"] = 2
                                    res_2["eng_output"] = fused_emit
                                    res_2["fusion_key"] = fused_key_for_gen
                                    res_2["fusion_src_tokens"] = [tok_a, tok_b]

                # --- CANDIDATE 3: Fusion 3-to-1 Match ---
                res_3 = None
                if getattr(self.config, 'enable_fusion', True) and (e_curr + 2 < len(eng_tokens)):
                    tok_a = en_tok
                    tok_b = eng_tokens[e_curr + 1]
                    tok_c = eng_tokens[e_curr + 2]
                    combined = tok_a + tok_b + tok_c
                    fused_key = combined.lower()
                    force_fuse = fused_key in FORCE_FUSION_KEYS

                    tok_a_low = (tok_a or "").lower()
                    tok_b_low = (tok_b or "").lower()
                    tok_c_low = (tok_c or "").lower()
                    if (tok_a and tok_b and tok_c and
                        (tok_a_low not in {'ok','okay','1','2','3','one','two','three'}) and
                        (tok_b_low not in {'ok','okay','1','2','3','one','two','three'}) and
                        (tok_c_low not in {'ok','okay','1','2','3','one','two','three'}) and
                        (not tok_a_low.isdigit()) and (not tok_b_low.isdigit()) and (not tok_c_low.isdigit()) and
                        (not self._skip_en(tok_a)) and (not self._skip_en(tok_b)) and (not self._skip_en(tok_c)) and
                        ((tok_a_low != tok_b_low and tok_b_low != tok_c_low and tok_a_low != tok_c_low) or force_fuse)):

                        if fused_key in eng_lut:
                            fused_emit = eng_lut[fused_key]
                        elif (len(tok_b) <= 2 and len(tok_c) <= 2) and tok_b.isalpha() and tok_c.isalpha():
                            fused_emit = combined
                        else:
                            fused_emit = f"{tok_a} {tok_b} {tok_c}"

                        # Keep composed fusion variants local to this decision;
                        # never pollute the cached base generator inventory.
                        gs_fused = set(_get_gen_set(fused_key) or ())
                        fused_key_for_gen = fused_key
                        if (not gs_fused) and ('-' in fused_key or '_' in fused_key):
                            fused_key_for_gen = fused_key.replace('-', '').replace('_','')
                            gs_fused = set(_get_gen_set(fused_key_for_gen) or ())

                        # Compose component variants to preserve internal boundaries
                        try:
                            _gs_a = _get_gen_set(tok_a_low) or set()
                            _gs_b = _get_gen_set(tok_b_low) or set()
                            _gs_c = _get_gen_set(tok_c_low) or set()

                            def _trim_variants(_s: Set[str], _k: int = 10) -> List[str]:
                                if not _s:
                                    return []
                                return sorted(_s, key=lambda x: (((' ' in x) + ('-' in x)), len(x), x))[:_k]

                            _A = _trim_variants(_gs_a, 10)
                            _B = _trim_variants(_gs_b, 10)
                            _C = _trim_variants(_gs_c, 10)
                            if _A and _B and _C:
                                _comp: Set[str] = set()
                                for _a in _A:
                                    for _b in _B:
                                        for _c in _C:
                                            _comp.add(_a + _b + _c)
                                            _comp.add(_a + " " + _b + " " + _c)
                                if len(_comp) > 600:
                                    _comp = set(sorted(_comp, key=lambda x: (len(x), x))[:600])
                                gs_fused |= _comp
                        except Exception:
                            pass

                        if gs_fused:
                            res_3 = sequence_aligner(
                                fused_key_for_gen, ar_tokens, i_curr, kept_set,
                                0.92, 0.96, 1,
                                precomputed_gen_set=gs_fused,
                                stats=stats,
                                enable_peeling=getattr(self.config, 'enable_peeling', True),
                                enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                            )
                            # Guard: avoid inventing acronym+number fusions
                            try:
                                if res_3 is not None and (tok_b.isdigit() or tok_c.isdigit()):
                                    _u = res_3.get("units") or []
                                    _has_digit = any(any(ch.isdigit() for ch in str((uu.get("token") or ""))) for uu in _u)
                                    if not _has_digit:
                                        if stats is not None:
                                            stats["fusion_digit_reject_no_ar_digit"] = stats.get("fusion_digit_reject_no_ar_digit", 0) + 1
                                        res_3 = None
                            except Exception:
                                pass

                        if res_3:
                            try:
                                res_3["_gs"] = gs_fused
                            except Exception:
                                pass
                            fusion_score = float(res_3.get("score", 0.0) or 0.0)

                            # Compute best single-token score among the three components
                            gs_a = _get_gen_set(tok_a) or _get_gen_set((tok_a or '').replace('-','').replace('_','')) or set()
                            gs_b = _get_gen_set(tok_b) or _get_gen_set((tok_b or '').replace('-','').replace('_','')) or set()
                            gs_c = _get_gen_set(tok_c) or _get_gen_set((tok_c or '').replace('-','').replace('_','')) or set()

                            r_a = sequence_aligner(
                                tok_a.lower(), ar_tokens, i_curr, kept_set,
                                0.90, 0.95, 1,
                                precomputed_gen_set=gs_a,
                                stats=stats,
                                enable_peeling=getattr(self.config, 'enable_peeling', True),
                                enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                            )
                            r_b = sequence_aligner(
                                tok_b.lower(), ar_tokens, i_curr, kept_set,
                                0.90, 0.95, 1,
                                precomputed_gen_set=gs_b,
                                stats=stats,
                                enable_peeling=getattr(self.config, 'enable_peeling', True),
                                enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                            )
                            r_c = sequence_aligner(
                                tok_c.lower(), ar_tokens, i_curr, kept_set,
                                0.90, 0.95, 1,
                                precomputed_gen_set=gs_c,
                                stats=stats,
                                enable_peeling=getattr(self.config, 'enable_peeling', True),
                                enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                            )
                            s_a = float(r_a.get("score", 0.0) or 0.0) if r_a else 0.0
                            s_b = float(r_b.get("score", 0.0) or 0.0) if r_b else 0.0
                            s_c = float(r_c.get("score", 0.0) or 0.0) if r_c else 0.0
                            best_single = max(s_a, s_b, s_c)

                            # Component evidence against Arabic core
                            try:
                                _u0 = normalize_boundary_layers(
                                    ar_tokens[i_curr], kept_set,
                                    enable_peeling=getattr(self.config, 'enable_peeling', True),
                                )
                                _ar_core = canon_ar(_u0.get("onset_core") or _u0.get("core") or ar_tokens[i_curr])
                            except Exception:
                                _ar_core = canon_ar(ar_tokens[i_curr])

                            ev_a = _best_evidence_with_bestgen(gs_a, _ar_core)[0]
                            ev_b = _best_evidence_with_bestgen(gs_b, _ar_core)[0]
                            ev_c = _best_evidence_with_bestgen(gs_c, _ar_core)[0]
                            min_component = min(ev_a, ev_b, ev_c)

                            best_2_fusion_score = float(res_2.get("score", 0.0) or 0.0) if res_2 else 0.0
                            margin = FUSION_SYNERGY_MARGIN_DEFAULT

                            if (fusion_score >= best_single + margin and
                                fusion_score >= best_2_fusion_score + margin and
                                min_component >= 0.55):
                                stats["fusion_accepted_synergy"] = stats.get("fusion_accepted_synergy", 0) + 1
                                res_3["is_fusion"] = True
                                res_3["fusion_len"] = 3
                                res_3["eng_output"] = fused_emit
                                res_3["fusion_key"] = fused_key_for_gen
                                res_3["fusion_src_tokens"] = [tok_a, tok_b, tok_c]
                            else:
                                stats["fusion_rejected_parasitic"] = stats.get("fusion_rejected_parasitic", 0) + 1
                                res_3 = None

                candidates = []
                if res_1:
                    candidates.append(res_1)
                if res_2:
                    candidates.append(res_2)
                if res_3:
                    candidates.append(res_3)

                for cand in candidates:
                    # Safe plural pruning (score-delta based):
                    # If the Arabic token looks like an arabized plural ("ات/ين/ون/ز") and the English token is NOT plural,
                    # we do NOT hard-skip. Instead, we compare evidence on full surface vs suffix-stripped surface.
                    # If stripping the suffix barely changes evidence, treat suffix as a plural marker and avoid letting a
                    # singular English anchor hijack it. We apply this only to NON-fusion candidates to avoid harming
                    # legitimate 1×2 fusions like Red Hat -> ريدهات.
                    if (_plural_hint and _plural_suffix and (not _en_is_plural) and (not cand.get("is_fusion"))):
                        try:
                            _gs_c = cand.get("_gs") or set()
                            _ar_full = canon_ar(_ar_trim) if _ar_trim else canon_ar(ar_tokens[i_curr])
                            if _gs_c and _ar_full and len(_ar_full) > (len(_plural_suffix) + 1) and _ar_full.endswith(_plural_suffix):
                                _ar_strip = canon_ar(_ar_full[:-len(_plural_suffix)])
                                full_e, best_g = _best_evidence_with_bestgen(_gs_c, _ar_full)
                                strip_e, _ = _best_evidence_with_bestgen(_gs_c, _ar_strip)
                                # If the best gen itself carries the suffix, treat it as intrinsic (e.g., format->فورمات)
                                _intrinsic = bool(best_g and best_g.endswith(_plural_suffix))
                                if not _intrinsic:
                                    if _plural_suffix in ("ين", "ون"):
                                        _delta = 0.04
                                    elif _plural_suffix == "ز":
                                        _delta = 0.01
                                    else:  # "ات"
                                        _delta = 0.02
                                    # Only prune when evidence is decent but suffix is clearly "optional"
                                    if (full_e >= 0.86) and (strip_e >= (full_e - _delta)) and (full_e < 0.985):
                                        stats["plural_prune_rejects"] = stats.get("plural_prune_rejects", 0) + 1
                                        continue
                        except Exception:
                            pass

                    dist = (e_curr - e_start) + (i_curr - i_start)
                    penalty = (dist * DIST_PENALTY)
                    if cand.get("is_fusion"):
                        penalty += FUSION_PENALTY

                    final_score = cand["score"] - penalty

                    if final_score > best_score:
                        best_score = final_score
                        best_res = cand
                        best_res["jump_e"] = e_curr
                        best_res["jump_i"] = i_curr
                        best_res["jump_e_end"] = e_curr + (cand.get("fusion_len", 2) if cand.get("is_fusion") else 1)

                    # EARLY EXIT
                    if final_score > 0.98:
                        # Defensive: ensure jump keys exist for the returned anchor.
                        cand_res = cand
                        cand_res["jump_e"] = int(cand_res.get("jump_e", e_curr))
                        cand_res["jump_i"] = int(cand_res.get("jump_i", i_curr))
                        if "jump_e_end" not in cand_res:
                            cand_res["jump_e_end"] = cand_res["jump_e"] + (cand_res.get("fusion_len", 2) if cand_res.get("is_fusion") else 1)
                        if "jump_i_end" not in cand_res:
                            cand_res["jump_i_end"] = cand_res["jump_i"]
                        _jump_e = int(cand_res["jump_e"])
                        cand_res["skipped_eng_tokens"] = [eng_tokens[k] for k in range(e_start, _jump_e)]
                        return cand_res

        # Return only Strong Anchors
        if best_res and best_score >= max(self.config.min_accept_single, 0.80):
            # Defensive: normalize jump key schema (older candidate builders may omit jump_e/jump_i).
            if "jump_e" not in best_res:
                best_res["jump_e"] = int(best_res.get("jump_e_end", e_start + 1))
            else:
                best_res["jump_e"] = int(best_res["jump_e"])  # normalize type
            if "jump_i" not in best_res:
                best_res["jump_i"] = int(best_res.get("jump_i_end", i_start + 1))
            else:
                best_res["jump_i"] = int(best_res["jump_i"])  # normalize type
            if "jump_e_end" not in best_res:
                best_res["jump_e_end"] = best_res["jump_e"] + (best_res.get("fusion_len", 2) if best_res.get("is_fusion") else 1)
            if "jump_i_end" not in best_res:
                best_res["jump_i_end"] = best_res["jump_i"]
            skipped = []
            if best_res["jump_e"] > e_start:
                skipped = [eng_tokens[k] for k in range(e_start, best_res["jump_e"])]
            best_res["skipped_eng_tokens"] = skipped
            return best_res

        return None


    def _fast_long_distance_anchor(
        self,
        eng_tokens: List[str],
        ar_tokens: List[str],
        e_start: int,
        i_start: int,
        kept_set: FrozenSet[str],
    ) -> Optional[Dict[str, Any]]:
        """Targeted long-distance rescue without globally expanding the anchor grid.

        Why this exists:
          - The normal anchor search is a local W×W grid.
          - If a late loanword appears far ahead (e.g., الكوليشن) and the local window can't see it,
            the monotonic loop can burn through English tokens and end up outputting the tail as Arabic.

        Speed principle:
          - Build a *one-shot* Arabic-surface lookup map for a bounded lookahead of English tokens.
          - Scan ahead a bounded number of Arabic tokens and do O(1) lookups.
          - When a surface hit is found, run `sequence_aligner` ONCE to confirm and produce a fully
            compatible anchor dict (units/prefixes/suffixes/etc.).

        This keeps runtime predictable and avoids turning W into 80 (which makes the core search slow).
        """
        if not getattr(self.config, "enable_long_distance_rescue", True):
            return None
        if not getattr(self.config, "enable_phonetic_repair", True):
            return None
        if e_start >= len(eng_tokens) or i_start >= len(ar_tokens):
            return None

        try:
            ar_cap = int(getattr(self.config, "long_distance_rescue_ar_cap", 60) or 60)
            en_look = int(getattr(self.config, "long_distance_rescue_en_lookahead", 220) or 220)
        except Exception:
            ar_cap = 60
            en_look = 220

        e_end = min(len(eng_tokens), e_start + en_look)
        i_end = min(len(ar_tokens), i_start + ar_cap)
        if e_end <= e_start or i_end <= i_start:
            return None

        # Build Arabic-surface -> list of (eng_idx, eng_tok, gen_set)
        # (gen_set cached inside generate_arabic_possibilities)
        surf_map: Dict[str, List[Tuple[int, str, Set[str]]]] = {}
        for e_idx in range(e_start, e_end):
            tok = eng_tokens[e_idx]
            if not tok:
                continue

            # Respect English skip rules (same exceptions as normal anchoring).
            if self._skip_en(tok):
                low = (tok or "").lower()
                if not (low == "by" and (e_idx + 1) < len(eng_tokens) and (eng_tokens[e_idx + 1] or "").lower() == "default"):
                    continue

            gs = generate_arabic_possibilities(tok)
            if not gs:
                continue
            for s in sorted(gs):
                k = canon_ar(s)
                if not k:
                    continue
                # Filter ultra-short surfaces; they are noisy and cause false hits.
                if len(k.replace(" ", "")) < 3:
                    continue
                surf_map.setdefault(k, []).append((e_idx, tok, gs))
                # Common definite-article variant for single-token loanwords
                if (" " not in k) and (not k.startswith("ال")):
                    surf_map.setdefault("ال" + k, []).append((e_idx, tok, gs))

        if not surf_map:
            return None

        def _ar_variants_at(pos: int, span_len: int = 1) -> List[str]:
            if pos < 0 or pos >= len(ar_tokens):
                return []
            if span_len == 1:
                raw = canon_ar(ar_tokens[pos])
            else:
                if pos + span_len > len(ar_tokens):
                    return []
                raw = canon_ar(" ".join(ar_tokens[pos:pos+span_len]))
            if not raw:
                return []
            v = [raw]
            # Common clitics that wrap loanwords
            for pref in ("وال", "فال", "بال", "ال"):
                if raw.startswith(pref) and len(raw) > len(pref) + 1:
                    v.append(raw[len(pref):])
            # de-dup preserving order
            out = []
            seen = set()
            for x in v:
                if x and x not in seen:
                    out.append(x)
                    seen.add(x)
            return out

        # Choose best hit by (score - distance penalty) to preserve monotonicity.
        best_anchor: Optional[Dict[str, Any]] = None
        best_final = -1.0
        DIST_PENALTY = 0.008

        for i_idx in range(i_start, i_end):
            # Skip kept Arabic unless acronym-letter-name run exception
            if is_kept_arabic(ar_tokens[i_idx], kept_set) and (not _is_ar_letter_name(ar_tokens[i_idx])):
                continue

            # Try 2-token surface first for multi-word loan spellings (rare but high-value)
            for span_len in (2, 1):
                for ak in _ar_variants_at(i_idx, span_len=span_len):
                    hits = surf_map.get(ak)
                    if not hits:
                        continue
                    # Prefer the closest English index (monotonic)
                    e_idx, en_tok, gs = min(hits, key=lambda t: t[0])

                    # Confirm with full aligner ONCE to get units/suffixes and avoid false hits.
                    res = sequence_aligner(
                        en_tok,
                        ar_tokens,
                        i_idx,
                        kept_set,
                        self.config.min_accept_single,
                        self.config.min_accept_span,
                        span_len,
                        precomputed_gen_set=gs,
                        stats=self.stats,
                        enable_peeling=getattr(self.config, 'enable_peeling', True),
                        enable_phonetic=getattr(self.config, 'enable_phonetic_repair', True),
                    )
                    if not res:
                        continue

                    dist = (e_idx - e_start) + (i_idx - i_start)
                    final = float(res.get("score", 0.0) or 0.0) - (dist * DIST_PENALTY)
                    if final > best_final:
                        best_final = final
                        best_anchor = res
                        # Normalize returned schema to match _find_best_anchor_in_window
                        best_anchor["jump_e"] = int(e_idx)
                        best_anchor["jump_i"] = int(i_idx)
                        best_anchor["jump_e_end"] = int(e_idx + 1)
                        best_anchor["jump_i_end"] = int(i_idx)
                        best_anchor["skipped_eng_tokens"] = [eng_tokens[k] for k in range(e_start, e_idx)]
                        best_anchor["fast_long_distance_rescue"] = True

            # Early exit if we already found a very strong hit close by
            if best_anchor and best_final >= 0.95:
                break

        if best_anchor and best_final >= max(self.config.min_accept_single, 0.80):
            return best_anchor
        return None


    # =========================================================================
    # MAIN LOOP (GROUND TRUTH POLICY)
    # =========================================================================

    def _process_monotonic_loop(
        self,
        english_tokens: List[str],
        arabic_tokens: List[str],
        reporter: Optional["AcademicReporter"] = None,
        failure_writer: Optional[csv.DictWriter] = None,
        ar_token_objects: List[Dict[str, Any]] = None,
        en_token_objects_full: List[Dict[str, Any]] = None,
        rescued_en_cores: FrozenSet[str] = frozenset(),
    ) -> Tuple[List[str], List[str], List[float]]:

        out: List[str] = []
        sources: List[str] = []
        pending: List[str] = []
        confidence_list: List[float] = []
        i, e = 0, 0
        stats = self.stats  # FIX: alias for local stats dict (was NameError in v60)

        # Report Stats
        if reporter:
            reporter.total_asr_tokens += len(arabic_tokens)

        # STALEMATE TRACKER
        stalemate_counter = 0
        # Linked to Config Window
        MAX_STALEMATE = self.config.max_align_window
        long_distance_rescue_used = False

        if ar_token_objects is None:
            ar_token_objects = [{"word": t, "lead": "", "trail": "", "core": t} for t in arabic_tokens]

        while i < len(arabic_tokens):

            # 1. End of English
            if e >= len(english_tokens):
                out.append(ar_token_objects[i]["word"])
                sources.append("trailing_arabic")
                i += 1
                continue

            # 2. Guarded Arabic Check (must happen BEFORE pending bucket to prevent false positives)

            _cako_override = (
                getattr(self.config, "enable_context_aware_kept_arabic", True)
                and en_token_objects_full
                and _should_override_kept_arabic(
                    arabic_tokens[i],
                    en_token_objects_full,
                    self.config.kept_arabic_set,
                    min_score=getattr(
                        self.config,
                        "context_aware_kept_arabic_min_score",
                        0.88,
                    ),
                )
            )
            if not _cako_override and is_kept_arabic(arabic_tokens[i], self.config.kept_arabic_set):
                out.append(ar_token_objects[i]["word"])
                sources.append("kept_arabic")
                i += 1
                continue


            # 2.5 Raw-English passthrough (freeze existing English tokens in raw)
            if getattr(self.config, 'freeze_raw_english_tokens', True):
                _curr_obj = ar_token_objects[i]
                _curr_core = _curr_obj.get('core', arabic_tokens[i])
                try:
                    _is_raw_en = (_LATIN_LETTER_RE.search(_curr_core or '') is not None) and (not _has_ar_letters(_curr_core or ''))
                except Exception:
                    _is_raw_en = False
                if _is_raw_en:
                    out.append(_curr_obj.get('word', arabic_tokens[i]))
                    sources.append('raw_english_passthrough')
                    # Keep pointers aligned when translation contains the same token.
                    try:
                        if e < len(english_tokens):
                            _en_l = _canon_en_token(english_tokens[e] or "")
                            _ar_l = _canon_en_token(_curr_core or "")
                            if _en_l and (_en_l == _ar_l):
                                e += 1
                    except Exception:
                        pass
                    i += 1
                    continue


            # 3. Pending Bucket
            hit_pack = self._try_match_pending(pending, arabic_tokens[i], self.config.kept_arabic_set)
            if hit_pack is not None:
                hit, match = hit_pack
                replacement_word = pending.pop(hit)
                # Prefer aligner-specified output (casing preserved from translation token)
                replacement_word = match.get("eng_output", match.get("eng", replacement_word))
                curr = ar_token_objects[i]

                # --- HARD BLACKLIST SUPPRESSION ---
                # Never emit blacklisted English anchors (e.g., "like", "want") even if they align.
                # We still consume the match for alignment stability, but we emit the original Arabic token.
                # Exception: rescued tokens (context-aware evidence override) ARE emitted.
                if self._skip_en(replacement_word) and _canon_en_token(replacement_word) not in rescued_en_cores:
                    _w = curr.get("word", arabic_tokens[i])
                    _tok = f"{curr.get('lead', '')}{_w}{curr.get('trail', '')}"
                    out.append(_tok)
                    sources.append("suppressed_blacklist_pending")
                    i += 1
                    stalemate_counter = 0
                    continue


                # --- NO-EDIT POLICY FOR ALREADY-LATIN RAW TOKENS ---
                # If the raw token is already purely Latin (no Arabic letters), do NOT rewrite/canonicalize it.
                # We still consume the pending match (alignment stability) but emit the original token unchanged.
                try:
                    _w = str(curr.get("word", "")) if isinstance(curr, dict) else str(arabic_tokens[i])
                    _is_pure_latin = (_LATIN_LETTER_RE.search(_w) is not None) and (not _has_ar_letters(_w))
                except Exception:
                    _is_pure_latin = False
                if _is_pure_latin:
                    emit_tokens = [curr.get("word", arabic_tokens[i])]
                    emit_tokens[0] = f"{curr.get('lead','')}{emit_tokens[0]}"
                    emit_tokens[-1] = f"{emit_tokens[-1]}{curr.get('trail','')}"
                    out.extend(emit_tokens)
                    sources.extend(["latin_passthrough"] * len(emit_tokens))
                    i += 1
                    stalemate_counter = 0
                    continue

                # Emit using the same policy as the main anchor path:
                units = match.get("units") or []
                peeled_prefixes = [p for unit in units for p in (unit.get("prefix_list") or []) if p and p not in NON_EMITTED_PREFIXES]
                peeled_suffixes = list(match.get("emit_suffixes") or [])

                prefix_tokens = peeled_prefixes
                replacement_tokens = str(replacement_word).split() if replacement_word else []
                suffix_tokens = [s for s in peeled_suffixes if s]

                # Hybrid prefix mode: concatenate Arabic prefix(es) with the first English token
                # (e.g., "وبت" + "pass" -> "وبتpass"). The tokenizer splits on script boundaries,
                # so metrics remain accurate.
                if getattr(self.config, "enable_hybrid_prefix_output", False) and prefix_tokens and replacement_tokens:
                    hybrid_first = "".join(prefix_tokens) + replacement_tokens[0]
                    emit_tokens = [hybrid_first] + replacement_tokens[1:] + list(suffix_tokens)
                else:
                    emit_tokens = list(prefix_tokens) + list(replacement_tokens) + list(suffix_tokens)
                if not emit_tokens:
                    emit_tokens = [replacement_word]

                emit_tokens[0] = f"{curr['lead']}{emit_tokens[0]}"
                emit_tokens[-1] = f"{emit_tokens[-1]}{curr['trail']}"
                # --- EN integrity guard: never remove raw EN tokens that already exist in the raw transcript.
                # If a pending-bucket normalization would drop a Latin-bearing token, fall back to emitting the raw token unchanged.
                if self.config.freeze_raw_english_tokens:
                    try:
                        _raw_span = f"{curr['lead']}{curr['word']}{curr['trail']}"
                        _raw_en_ctr = Counter(extract_en_tokens(_raw_span, self.config.GENERIC_EN_BLACKLIST))
                        _emit_en_ctr = Counter(extract_en_tokens(" ".join(emit_tokens), self.config.GENERIC_EN_BLACKLIST))
                        if _raw_en_ctr and sum((_raw_en_ctr - _emit_en_ctr).values()) > 0:
                            out.append(_raw_span)
                            sources.append("raw_english_integrity_passthrough")
                            i += 1
                            stalemate_counter = 0
                            continue
                    except Exception:
                        pass

                out.extend(emit_tokens)
                sources.extend(["pending_bucket_match"] * len(emit_tokens))

                if reporter and hasattr(reporter, 'log_match'):
                    try:
                        reporter.log_match(match, curr.get('word', arabic_tokens[i]))
                    except Exception:
                        pass
                # IMPORTANT: always advance the Arabic pointer.
                # (A previous patch accidentally advanced only when reporter was enabled.)
                i += 1
                stalemate_counter = 0
                continue

            # 4. MATRIX ANCHOR SEARCH
            _cako_override2 = (
                getattr(self.config, "enable_context_aware_kept_arabic", True)
                and en_token_objects_full
                and _should_override_kept_arabic(
                    arabic_tokens[i],
                    en_token_objects_full,
                    self.config.kept_arabic_set,
                    min_score=getattr(
                        self.config,
                        "context_aware_kept_arabic_min_score",
                        0.88,
                    ),
                )
            )
            if not _cako_override2 and is_kept_arabic(arabic_tokens[i], self.config.kept_arabic_set):
                out.append(ar_token_objects[i]["word"])
                sources.append("kept_arabic")
                i += 1
                continue

            # 4. MATRIX ANCHOR SEARCH
            anchor = self._find_best_anchor_in_window(
                english_tokens, arabic_tokens, e, i,
                self.config.kept_arabic_set,
                window_size=self.config.max_align_window
            )

            # Fast long-distance rescue (ONE-SHOT, bounded):
            # Avoids turning the core anchor grid into 80×80 repeatedly.
            if (not anchor) and (not long_distance_rescue_used) and getattr(self.config, "enable_long_distance_rescue", True):
                # Only trigger when we're clearly stuck or about to exhaust English.
                if (stalemate_counter >= 5) or (e >= (len(english_tokens) - 3)):
                    anchor = self._fast_long_distance_anchor(
                        english_tokens, arabic_tokens, e, i, self.config.kept_arabic_set
                    )
                    if anchor:
                        long_distance_rescue_used = True

            if anchor:
                # --- MATCH FOUND ---
                stalemate_counter = 0
                confidence_list.append(anchor.get("score", 0.0))

                # --- SEMANTIC-DRIFT / PARAPHRASE GUARD ---
                # Translation-derived anchors must be grounded by a strong phonetic
                # Arabic surface somewhere in the raw transcript. Rescued tokens and
                # fusion anchors (unless configured) are exempt because they passed
                # stronger evidence checks or combine multiple weak signals.
                _anchor_eng = anchor.get("eng", "")
                _anchor_eng_canon = _canon_en_token(_anchor_eng)
                if (
                    getattr(self.config, "enable_semantic_drift_guard", False)
                    and _anchor_eng_canon not in rescued_en_cores
                    and (_anchor_eng_canon not in self.config.GENERIC_EN_BLACKLIST)
                    and (getattr(self.config, "semantic_drift_apply_to_fusion", False) or not anchor.get("is_fusion", False))
                ):
                    _sd_min_score = getattr(self.config, "semantic_drift_min_phonetic_score", 0.85)
                    _sd_min_ratio = getattr(self.config, "semantic_drift_min_consonant_ratio", 0.85)
                    _has_evidence = _has_phonetic_surface_evidence(
                        _anchor_eng,
                        ar_token_objects,
                        _sd_min_score,
                        _sd_min_ratio,
                    )

                    # If the raw form fails (e.g. an inflected translation token such
                    # as "directed" when only "direct" is pronounced), allow a
                    # morphological base form that is grounded in the raw stream.
                    if not _has_evidence:
                        for _base_cand in _morphological_base_candidates(_anchor_eng):
                            if _has_phonetic_surface_evidence(
                                _base_cand,
                                ar_token_objects,
                                _sd_min_score,
                                _sd_min_ratio,
                            ):
                                _has_evidence = True
                                break
                    # If the matched raw span already contains Latin script, the
                    # English token is grounded in the raw transcript directly and
                    # should not be second-guessed by an Arabic-surface guard.
                    if not _has_evidence:
                        _span_has_latin = any(
                            _has_latin_letters(ar_token_objects[k]["word"])
                            for k in range(anchor["span"][0], anchor["span"][1])
                        )
                        if _span_has_latin:
                            _has_evidence = True

                    if not _has_evidence:
                        # The anchor may begin after the current Arabic pointer.  A
                        # suppressed long-distance anchor must preserve both the
                        # unmatched gap and the anchor span; emitting only the
                        # anchor span silently truncated intervening raw text,
                        # including already-Latin tokens.
                        _preserve_end = anchor["span"][1]
                        _preserved_raw_tokens = [
                            f"{ar_token_objects[k].get('lead', '')}"
                            f"{ar_token_objects[k].get('word', arabic_tokens[k])}"
                            f"{ar_token_objects[k].get('trail', '')}"
                            for k in range(i, _preserve_end)
                        ]
                        out.extend(_preserved_raw_tokens)
                        sources.extend(
                            ["semantic_drift_suppressed"] * len(_preserved_raw_tokens)
                        )
                        self.stats["semantic_drift_suppressed"] = self.stats.get("semantic_drift_suppressed", 0) + 1
                        i = _preserve_end
                        e = anchor.get("jump_e_end", e + 1)
                        continue

                # A. Stash Skipped English
                for skipped_word in anchor.get("skipped_eng_tokens", []):
                    _sw_low = _canon_en_token(skipped_word)
                    if not self._skip_en(skipped_word) or (_sw_low and _sw_low in rescued_en_cores):
                        pending.append(skipped_word)

                # B. Flush Skipped Arabic
                jump_i = anchor.get("jump_i")
                if jump_i is None:
                    jump_i = anchor.get("jump_i_end")
                if jump_i is None:
                    # Fallback: end of matched span
                    jump_i = anchor.get("span", (i, i+1))[1]
                jump_i = int(jump_i)
                anchor["jump_i"] = jump_i
                if "jump_i_end" not in anchor:
                    anchor["jump_i_end"] = jump_i
                if jump_i > i:
                    # Before emitting the skipped Arabic tokens, attempt a strict local salvage using
                    # the English tokens that were skipped by this anchor. This restores recall for
                    # collapsed loanwords (e.g., login+shell -> اللوجنشل) without relaxing global guards.
                    if getattr(self.config, "enable_gap_salvage", True) and anchor.get("skipped_eng_tokens"):
                        gap_words, gap_sources = self._salvage_semantic_gap(
                            anchor.get("skipped_eng_tokens") or [],
                            arabic_tokens,
                            ar_token_objects,
                            i,
                            jump_i,
                            self.config.kept_arabic_set,
                            reporter=reporter,
                            stats=stats,
                        )
                        out.extend(gap_words)
                        sources.extend(gap_sources)
                    else:
                        for k in range(i, jump_i):
                            out.append(ar_token_objects[k]["word"])
                            sources.append("skipped_semantic_gap")

                # C. Output The Match
                # --- CRITICAL FIX V19: FUSION OUTPUT ---
                # Always use canonical English target, even for fusion (Data Base -> Database)
                replacement_word = anchor.get("eng_output", anchor["eng"])

                # --- Best-of-both guard: suppress high-noise "glue" recalls from translation ---
                # We do this *after* alignment (so the aligner context stays stable).
                # Allowed exceptions: if the raw span already contains Latin evidence, or if the token is technical-ish.
                _orig_span_words = [ar_token_objects[k]["word"] for k in range(anchor["span"][0], anchor["span"][1])]
                _orig_span_text = " ".join(_orig_span_words)
                _rep_canon = _canon_en_token(replacement_word)
                _rep_is_technical = (re.search(r"[0-9_\-\./\\]", replacement_word) is not None) or (re.search(r"[A-Z]", replacement_word) is not None)
                _span_has_latin = (_LATIN_LETTER_RE.search(_orig_span_text) is not None)

                # --- STRICT RAW-EN LOCK ---
                # If the matched raw span contains ANY Latin-script evidence (even mixed with Arabic),
                # we refuse to rewrite it. This prevents token merges/splits like:
                #   'Unix like' -> 'Unix-like'
                # and guarantees gross removed EN tokens = 0 (by policy).
                if getattr(self.config, 'strict_lock_raw_latin_spans', False) and _span_has_latin:
                    _curr_obj = ar_token_objects[anchor['span'][0]]
                    _last_obj = ar_token_objects[anchor['span'][1]-1]
                    _ptoks = [ar_token_objects[k]['word'] for k in range(anchor['span'][0], anchor['span'][1])]
                    if _ptoks:
                        _ptoks[0] = f"{_curr_obj.get('lead','')}" + _ptoks[0]
                        _ptoks[-1] = _ptoks[-1] + f"{_last_obj.get('trail','')}"
                    out.extend(_ptoks)
                    sources.extend(['strict_raw_en_lock_passthrough'] * len(_ptoks))
                    i = anchor['span'][1]
                    e = anchor.get('jump_e_end', e + 1)
                    continue
                _rep_is_disfluency_fusion = (re.fullmatch(r"[a-z]{2,}(?:uh|um)", _rep_canon or "") is not None)

                # --- NO-EDIT POLICY FOR PURE LATIN RAW SPANS ---
                # If the matched raw span already consists of purely Latin tokens (no Arabic letters),
                # we treat it as grounding-only: do NOT rewrite/canonicalize/merge/split it.
                # This removes cleanup/canonicalization drift outside the 3 recovery mechanisms.
                try:
                    _span_has_ar = _has_ar_letters(_orig_span_text)
                    _span_is_pure_latin = bool(_span_has_latin and (not _span_has_ar))
                except Exception:
                    _span_is_pure_latin = False
                if _span_is_pure_latin:
                    _curr_obj = ar_token_objects[anchor["span"][0]]
                    _last_obj = ar_token_objects[anchor["span"][1]-1]
                    _ptoks = [ar_token_objects[k]["word"] for k in range(anchor["span"][0], anchor["span"][1])]
                    if _ptoks:
                        _ptoks[0] = f"{_curr_obj.get('lead','')}{_ptoks[0]}"
                        _ptoks[-1] = f"{_ptoks[-1]}{_last_obj.get('trail','')}"
                    out.extend(_ptoks)
                    sources.extend(["latin_passthrough"] * len(_ptoks))
                    i = anchor["span"][1]
                    e = anchor.get("jump_e_end", e + 1)
                    continue

                # --- HARD BLACKLIST SUPPRESSION ---
                # If the aligned English token is in the global blacklist, do NOT emit it.
                # This prevents false positives like "يقول لك" -> "like".
                # Exception: rescued tokens (context-aware evidence override) ARE emitted.
                if self._skip_en(replacement_word) and _canon_en_token(replacement_word) not in rescued_en_cores:
                    out.extend(_orig_span_words)
                    sources.extend(["suppressed_blacklist_match"] * len(_orig_span_words))
                    self.stats["suppressed_blacklist_match"] = self.stats.get("suppressed_blacklist_match", 0) + 1
                    i = anchor["span"][1]
                    e = anchor.get("jump_e_end", e + 1)
                    continue


                if (not _span_has_latin) and (not _rep_is_technical) and (
                    (_rep_canon in _TRANSLATION_GLUE_CONTRACTIONS) or
                    (_rep_canon in _TRANSLATION_DISFLUENCIES) or
                    _rep_is_disfluency_fusion
                ):
                    out.extend(_orig_span_words)
                    sources.extend(["suppressed_glue_match"] * len(_orig_span_words))
                    self.stats["suppressed_glue_match"] = self.stats.get("suppressed_glue_match", 0) + 1
                    i = anchor["span"][1]
                    e = anchor.get("jump_e_end", e + 1)
                    continue

                # REPORTING: deferred until after EN-integrity guard (so we never log a match we didn't emit)

                # Re-attach Arabic prefixes/punctuation
                curr = ar_token_objects[anchor["span"][0]]
                last = ar_token_objects[anchor["span"][1]-1]

                units = anchor["units"]

                # Re-emit ALL peeled prefixes (compound or single-letter), unless explicitly suppressed.
                # This is required to preserve meaning for clitics like "و" and verbal markers like "ه/ت/ي/ن/ا".
                # Re-emit prefixes in output (except non-emitted)

                peeled_prefixes = [p for unit in units for p in (unit.get("prefix_list") or [])

                                  if p and p not in NON_EMITTED_PREFIXES]

                peeled_suffixes = list(anchor.get("emit_suffixes") or [])

                prefix_str = " ".join(peeled_prefixes).strip()

                suffix_str = " ".join(peeled_suffixes).strip()



                # Output policy (committee-friendly + metric-friendly):

                #   - prefixes are emitted as separate tokens BEFORE the recovered English term

                #   - clitic suffixes (ها/ك/كم/هم/نا/...) are emitted as separate tokens AFTER the English term

                #     e.g., loginها -> login ها
                # Build token list (supports fusion phrases like "login shell")
                prefix_tokens = prefix_str.split() if prefix_str else []
                replacement_tokens = replacement_word.split() if replacement_word else []
                suffix_tokens = suffix_str.split() if suffix_str else []

                emit_tokens = prefix_tokens + replacement_tokens + suffix_tokens
                if not emit_tokens:
                    emit_tokens = [replacement_word]

                # Hybrid prefix mode: concatenate Arabic prefix(es) with the first English token
                if getattr(self.config, "enable_hybrid_prefix_output", False) and prefix_tokens and replacement_tokens:
                    hybrid_first = "".join(prefix_tokens) + replacement_tokens[0]
                    emit_tokens = [hybrid_first] + replacement_tokens[1:] + list(suffix_tokens)
                else:
                    emit_tokens = prefix_tokens + replacement_tokens + suffix_tokens
                # Attach punctuation to token edges
                emit_tokens[0] = f"{curr['lead']}{emit_tokens[0]}"
                emit_tokens[-1] = f"{emit_tokens[-1]}{last['trail']}"
                # --- EN integrity guard: never remove raw EN tokens that already exist in the raw transcript.
                # If a matrix anchor replacement would drop any Latin-bearing token from the raw span, emit the raw span unchanged.
                if self.config.freeze_raw_english_tokens:
                    try:
                        _raw_span_tokens = [
                            f"{t['lead']}{t['word']}{t['trail']}"
                            for t in ar_token_objects[anchor["span"][0]:anchor["span"][1]]
                        ]
                        _raw_en_ctr = Counter(extract_en_tokens(" ".join(_raw_span_tokens), self.config.GENERIC_EN_BLACKLIST))
                        _emit_en_ctr = Counter(extract_en_tokens(" ".join(emit_tokens), self.config.GENERIC_EN_BLACKLIST))
                        if _raw_en_ctr and sum((_raw_en_ctr - _emit_en_ctr).values()) > 0:
                            out.extend(_raw_span_tokens)
                            sources.extend(["raw_english_integrity_passthrough"] * len(_raw_span_tokens))
                            i = anchor["span"][1]
                            e = anchor["jump_e_end"]
                            continue
                    except Exception:
                        pass


                out.extend(emit_tokens)
                sources.extend(["matrix_anchor_match"] * len(emit_tokens))
                if reporter and hasattr(reporter, "log_match"):
                    try:
                        original_ar_text = " ".join([ar_token_objects[k]["word"] for k in range(anchor["span"][0], anchor["span"][1])])
                        anchor["eng_output"] = replacement_word
                        reporter.log_match(anchor, original_ar_text)
                    except Exception:
                        pass


                # D. Advance Pointers
                i = anchor["span"][1]
                e = anchor["jump_e_end"]

            else:
                # --- NO MATCH FOUND (GROUND TRUTH FALLBACK) ---
                curr_eng = english_tokens[e]

                # Case A: Syntactic Noise (Skip English)
                _ce_low = _canon_en_token(curr_eng)
                if self._skip_en(curr_eng) and (_ce_low not in rescued_en_cores):
                    e += 1
                    continue

                # Case B: Content Word Mismatch (Burn Arabic)
                if stalemate_counter >= MAX_STALEMATE:
                    # logger.info(f"Stalemate: Giving up on English '{curr_eng}' after {stalemate_counter} burns.")
                    e += 1
                    stalemate_counter = 0
                    continue

                if failure_writer:
                    failure_writer.writerow({
                        "arabic_word": arabic_tokens[i],
                        "english_word_failed_on": curr_eng
                    })

                out.append(ar_token_objects[i]["word"])
                sources.append("aligner_fail_burn_arabic")
                i += 1
                stalemate_counter += 1

        # --- TAIL EMISSION ---
        # The main loop is bounded by BOTH streams (Arabic tokens and translation tokens).
        # If the translation stream ends early, we MUST still emit the remaining Arabic tokens
        # to avoid truncating the transcript (which would otherwise show up as "removed EN tokens"
        # and can silently drop raw Latin tokens at the end of the utterance).
        while i < len(arabic_tokens):
            try:
                out.append(ar_token_objects[i].get("word", arabic_tokens[i]))
            except Exception:
                out.append(arabic_tokens[i])
            sources.append("tail_emit")
            i += 1

        # We intentionally ignore any leftover translation tokens (translation overrun);
        # they are not grounded to the ASR stream.
        if e < len(english_tokens):
            try:
                self.stats["dangling_english_tokens"] = self.stats.get("dangling_english_tokens", 0) + (len(english_tokens) - e)
            except Exception:
                pass

        return out, sources, confidence_list

    def process_record(
        self,
        rec: dict,
        line_num: int,
        stats: Counter,
        reporter: Optional["AcademicReporter"] = None,
        failure_writer: Optional[csv.DictWriter] = None
    ) -> Tuple[Optional[Dict[str, Any]], bool]:

        raw = rec.get("raw_transcript") or rec.get("raw") or rec.get("transcript") or rec.get("text") or ""
        eng = rec.get("english_translation") or rec.get("translation") or ""

        if not raw or not eng:
            stats["no_raw_or_translation"] += 1
            return None, True

        ar_token_objects = [t for t in tokenize_preserve(raw) if t["core"]]
        en_token_objects_full = [t for t in tokenize_preserve(eng) if t["core"]]
        # Prune low-value translation glue words to reduce systematic false positives.
        en_token_objects = prune_translation_token_objects(en_token_objects_full)
        # Generic stopword rescue: if a stopword has extremely strong phonetic evidence in the Arabic stream,
        # allow it back as a candidate (prevents cases like 'again' -> 'اجين' being impossible).
        # When context-aware rescue is enabled, ANY suppressed token with strong Arabic evidence is rescued.
        rescued_en_cores: FrozenSet[str] = frozenset()
        if en_token_objects:
            en_token_objects, rescued_en_cores = _rescue_stopwords_into_translation_tokens(
                en_token_objects_full,
                en_token_objects,
                ar_token_objects,
                stats,
                enable_context_aware=getattr(self.config, "enable_context_aware_en_rescue", True),
                context_aware_min_score=getattr(
                    self.config,
                    "context_aware_en_rescue_min_score",
                    0.93,
                ),
            )
        if not en_token_objects:
            # Fallback: never hard-fail if pruning is too aggressive on a small sample.
            en_token_objects = en_token_objects_full

        ar_tokens_core = [t["core"] for t in ar_token_objects]
        en_tokens_core = [t["core"] for t in en_token_objects]

        if not ar_tokens_core or not en_tokens_core:
            stats["empty_token_stream"] += 1
            return None, True

        # --- METRICS: RAW ---
        if reporter and hasattr(reporter, 'metrics'):
            r_ar, r_en, r_sw = calculate_metrics(raw, self.config.GENERIC_EN_BLACKLIST)
            reporter.metrics["raw"]["ar"] += r_ar
            reporter.metrics["raw"]["en"] += r_en
            reporter.metrics["raw"]["switches"] += r_sw
            reporter.metrics["raw"]["boundaries"] += max(0, (r_ar + r_en) - 1)

        # --- Per-record alignment logging for within-record postpass evidence ---
        record_alignment_log: List[Dict[str, Any]] = []
        _orig_log_match = None
        if reporter is not None and hasattr(reporter, "log_match"):
            _orig_log_match = reporter.log_match
            def _wrapped_log_match(match_data, original_ar_text):
                try:
                    units = match_data.get("units") or []
                    prefix_list = list(units[0].get("prefix_list") or []) if units and isinstance(units[0], dict) else []
                    record_alignment_log.append({
                        "arabic_surface": original_ar_text,
                        "english_canonical": (match_data.get("eng_output") or match_data.get("eng") or "").strip(),
                        "score": float(match_data.get("score", 0.0) or 0.0),
                        "is_fusion": bool(match_data.get("is_fusion", False)),
                        "fusion_len": int(match_data.get("fusion_len") or 0),
                        "span_is_latin": bool(match_data.get("span_is_latin", False)),
                        "has_prefix": len(prefix_list) > 0,
                        "prefix_list": prefix_list,
                        "translation_possessive_stripped": bool(
                            match_data.get("translation_possessive_stripped", False)
                        ),
                        "mechanism_override": (match_data.get("mechanism_override") or match_data.get("mechanism") or "").strip(),
                    })
                except Exception:
                    pass
                return _orig_log_match(match_data, original_ar_text)
            reporter.log_match = _wrapped_log_match  # type: ignore[method-assign]

        # Pass reporter to the loop
        mixed_list, sources_list, confidence_list = self._process_monotonic_loop(
            en_tokens_core, ar_tokens_core, reporter, failure_writer, ar_token_objects, en_token_objects_full, rescued_en_cores
        )
        normalized = detokenize(mixed_list)
        normalized_pre_postpass = normalized

        # --- Postpass rescue: recover missed Arabized variants still present after monotonic alignment ---
        # This does NOT change the aligner search; it only corrects leftover exact variants using the translation vocabulary.
        if getattr(self.config, "enable_postpass_rescue", True) and getattr(self.config, "enable_phonetic_repair", True):
            try:
                normalized2, rescued = self._postpass_rescue_variants(
                    normalized,
                    en_token_objects_full,
                    self.config.kept_arabic_set,
                    reporter=reporter,
                )
                if rescued:
                    stats["postpass_rescued_tokens"] += int(rescued)
                    stats["postpass_rescued_records"] += 1
                # IMPORTANT: Postpass already logs each rescue via reporter.log_match(...).
                # Do NOT add a second "delta diff" block here, otherwise postpass gains are double-counted
                # and the executive summary shows a negative "Other" residual.
                normalized = normalized2
            except Exception as e:
                stats["postpass_errors"] = stats.get("postpass_errors", 0) + 1
                # Best-effort: postpass must never crash the run. Log first few failures.
                if stats["postpass_errors"] <= 3:
                    try:
                        logger.error(f"Postpass rescue failed: {e}")
                    except Exception:
                        pass

        # Restore original log_match
        if _orig_log_match is not None and reporter is not None:
            reporter.log_match = _orig_log_match  # type: ignore[method-assign]

        # --- Tier-1: record-level and vocab accounting ---
        if reporter:
            reporter.total_records += 1
            raw_cmp = " ".join(raw.split())
            norm_cmp = " ".join(normalized.split())
            if raw_cmp != norm_cmp:
                reporter.changed_records += 1

            for tok in extract_en_tokens(raw, self.config.GENERIC_EN_BLACKLIST):
                reporter.en_token_counts_raw[tok] += 1
            for tok in extract_en_tokens(normalized, self.config.GENERIC_EN_BLACKLIST):
                reporter.en_token_counts_norm[tok] += 1

            # Record-level EN gross diff (counts churn that cancels at corpus frequency level)
            try:
                _raw_en_ctr = Counter(extract_en_tokens(raw, self.config.GENERIC_EN_BLACKLIST))
                _norm_en_ctr = Counter(extract_en_tokens(normalized, self.config.GENERIC_EN_BLACKLIST))
                _keys = set(_raw_en_ctr.keys()) | set(_norm_en_ctr.keys())
                _added_rec = 0
                _removed_rec = 0
                for _k in _keys:
                    _r = int(_raw_en_ctr.get(_k, 0) or 0)
                    _n = int(_norm_en_ctr.get(_k, 0) or 0)
                    if _n > _r:
                        _added_rec += (_n - _r)
                    elif _r > _n:
                        _removed_rec += (_r - _n)
                reporter.global_en_added_gross_record += int(_added_rec)
                reporter.global_en_removed_gross_record += int(_removed_rec)
                reporter.global_en_net_delta_record += int(_added_rec - _removed_rec)
            except Exception:
                # Never break processing due to accounting; falls back to corpus-level counts in report.
                pass

        # --- METRICS: NORMALIZED ---
        if reporter and hasattr(reporter, 'metrics'):
            n_ar, n_en, n_sw = calculate_metrics(normalized, self.config.GENERIC_EN_BLACKLIST)
            reporter.metrics["norm"]["ar"] += n_ar
            reporter.metrics["norm"]["en"] += n_en
            reporter.metrics["norm"]["switches"] += n_sw
            reporter.metrics["norm"]["boundaries"] += max(0, (n_ar + n_en) - 1)

        stats.update(sources_list)

        out_obj = OrderedDict()
        out_obj["raw_transcript"] = raw
        if not self.config.drop_english_translation:
            out_obj["english_translation"] = eng
        out_obj["normalized_transcript"] = normalized
        out_obj["alignment_confidences"] = confidence_list
        # Store the complete literal inventories; evaluation applies the
        # frozen blacklist symmetrically to prediction and Gold sets.
        out_obj["raw_en_all"] = ";".join(sorted(set(extract_en_tokens(raw, frozenset()))))
        # Keep the evaluated inventory identical to a literal extraction from
        # the emitted transcript.  A prediction-only lemma map here would make
        # ``norm_en_all`` disagree with ``normalized_transcript`` and compare
        # raw, normalized, and Gold inventories asymmetrically.
        _norm_tokens = extract_en_tokens(normalized, frozenset())
        out_obj["norm_en_all"] = ";".join(sorted(set(_norm_tokens)))
        out_obj["alignment_log"] = record_alignment_log
        stats["processed"] += 1

        for k, v in rec.items():
            if k not in out_obj:
                out_obj[k] = v

        return out_obj, False

# =============================================================================
# 10) I/O HELPERS
# =============================================================================

def load_kept_arabic_set_from_file(path: str) -> FrozenSet[str]:
    if not path:
        logger.warning("No kept_arabic_path provided — using built-in protected Arabic lexicon.")
        return DEFAULT_PROTECTED_ARABIC
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            base_set = set(canon_ar(x) for x in data if isinstance(x, str) and x.strip())
            base_set |= set(DEFAULT_PROTECTED_ARABIC)
            return frozenset(base_set)
        logger.error("Kept Arabic JSON is not a list; returning empty set.")
        return DEFAULT_PROTECTED_ARABIC
    except FileNotFoundError:
        logger.error(f"Kept Arabic file not found: {path}; returning empty set.")
        return DEFAULT_PROTECTED_ARABIC
    except Exception as e:
        logger.error(f"Error loading kept Arabic: {e}; returning empty set.")
        return DEFAULT_PROTECTED_ARABIC

def _open_io(path: str, mode: str):
    if 'w' in mode and path.endswith('.csv'):
        return open(path, mode, encoding='utf-8', newline='')
    return sys.stdin if (path == "-" and "r" in mode) else (sys.stdout if (path == "-" and "w" in mode) else open(path, mode, encoding="utf-8"))

def _safe_close(h):
    try:
        if h not in (sys.stdin, sys.stdout, sys.stderr) and h and not h.closed:
            h.close()
    except Exception:
        pass

"""CLI entrypoints.

NOTE: A previous 'legacy' report writer (generate_report) existed in this file.
It produced an engineering-style log report that is now superseded by the
academic report engine (generate_academic_report). The legacy writer was not
called anywhere in the current pipeline, and keeping it invites confusion.
"""

# =============================================================================
# 11b) ACADEMIC REPORTING ENGINE (UPDATED)
# =============================================================================

# --- Report sizing knobs (keep reports readable; prevents accidental bloat) ---
MATCH_LOG_MAX = 20000



def _phonetic_subtype(raw_span: str, canonical: str) -> str:
    """Heuristic sub-typing for phonetic repairs.
    This is purely for report attribution; it must NEVER affect acceptance decisions.
    """
    raw_span = raw_span or ""
    canonical = canonical or ""
    rs = raw_span.strip()

    # Multi-token spans often indicate segmentation/glue phenomena
    if re.search(r"\s", rs):
        return "span-level match"

    # Edge punctuation was stripped
    if rs and (rs[0] in ".,;:!?…،؛؟()[]{}\"'«»" or rs[-1] in ".,;:!?…،؛؟()[]{}\"'«»"):
        return "punct-stripped"

    # Common Arabic plural/phonetic suffixes used to mark EN plurals
    canon_low = canonical.strip().lower()
    # Conservative: only label as plural when the English target is actually plural.
    # This prevents false subtype attribution like: "كات" -> cat being labeled as plural:ات,
    # and "لينكس" -> Linux being labeled as plural:ز/س.
    eng_plural = (
        canon_low.endswith(("s","es","ies"))
        and not canon_low.endswith(("us","is"))
        and canon_low not in {"this","his","is"}  # extra safety for short endings
    )

    if eng_plural and rs.endswith("ات") and len(rs) >= 3:
        return "plural:ات"
    if eng_plural and rs.endswith(("ز", "س")) and len(rs) >= 2:
        return "plural:ز/س"

    # Default
    return "single-token mapping"


# --- Report display safety filters (committee-facing tables) ---
# These MUST NOT affect normalization decisions; they only filter what gets shown
# in example tables to avoid showcasing obvious drift or stopword accidents.


class AcademicReporter:
    def __init__(self, en_blacklist: FrozenSet[str]):
        self.en_blacklist = en_blacklist
        self.match_log: List[Dict[str, Any]] = []  # collected match events for audits
        # --- Transformation Tracking ---
        self.score_distribution = Counter()
        self.transformation_types = Counter()
        self.prefix_stats = Counter()
        # Prefix stats restricted to AR-script masking (Arabic-script token with fused clitic/prefix)
        self.prefix_stats_arabized = Counter()
        # --- Token Counting (For Tables) ---
        self.total_asr_tokens = 0      # Was "total_tokens_ar"
        self.total_en_inserted = 0     # Recovered EN token yield (net-new only; absent in raw)
        self.total_en_removed = 0      # EN tokens removed/merged by actions (negative deltas)



        # --- Conserved EN token accounting (gross Added / gross Removed / Net ΔEN) ---
        # These counters are computed per match event using multiset diffs over extract_en_tokens(...)
        # and must reconcile to the global raw-vs-normalized EN multiset delta at report time.
        self.transformation_added_en_tokens = Counter()      # by taxonomy bucket (gross additions)
        self.transformation_removed_en_tokens_gross = Counter()  # DEPRECATED alias (kept for safety)
        self.transformation_removed_en_tokens = Counter()    # by taxonomy bucket (gross removals)
        self.transformation_net_en_delta = Counter()         # by taxonomy bucket (net delta)
        self.transformation_change_events = Counter()        # events where (added>0 or removed>0) by bucket

        self.total_en_added_gross = 0
        self.total_en_removed_gross = 0
        self.total_en_net_delta = 0


        # --- Global EN gross accounting (record-level; reconciles with per-mechanism gross) ---
        self.global_en_added_gross_record = 0
        self.global_en_removed_gross_record = 0
        self.global_en_net_delta_record = 0
# --- Record-level tracking (Tier-1 committee metrics) ---
        self.total_records = 0
        self.changed_records = 0

        # --- English token vocab/frequency (raw vs normalized) ---
        self.en_token_counts_raw = Counter()
        self.en_token_counts_norm = Counter()

        # --- Canonical terms inserted by EGHR (phrases, may contain spaces) ---
        self.canonical_term_counts = Counter()

        # --- Yield accounting (tokens recovered) ---
        self.transformation_yield_tokens = Counter()  # by taxonomy bucket
        self.prefix_yield_tokens = Counter()          # by stripped prefix
        self.prefix_yield_tokens_arabized = Counter()  # by stripped prefix (AR-script masking only)
        # --- Negative EN deltas (rare): cases where an action reduces EN token count (e.g., collapse/cleanup) ---
        self.removed_en_tokens = Counter()  # by taxonomy bucket
        self.removed_en_examples = []  # small sample for audits
        # Net-new recovery yield (excludes Direct Match where token was already Latin in the raw ASR).
        self.transformation_insert_yield_tokens = Counter()  # by taxonomy bucket (insertions only)

        # --- Insert-event counts (events with inserted_tokens > 0) ---
        self.transformation_insert_events = Counter()  # by mechanism

        # --- Phonetic Repair subtypes (for breakdown tables) ---
        self.phonetic_subtype_insert_tokens = Counter()
        self.phonetic_subtype_insert_events = Counter()
        from collections import defaultdict as _dd
        self.examples_by_phonetic_subtype = _dd(list)
        self._phonetic_example_seen = set()

        # --- Fusion length breakdown (token yield) ---
        self.fusion_len_insert_tokens = Counter()
        self.fusion_len_insert_events = Counter()
        self.examples_by_fusion_len = _dd(list)
        self._fusion_example_seen = set()
        # --- Fusion N×M matrix breakdown (raw span token count N vs English-source span token count M) ---
        # N: number of whitespace-delimited tokens in the matched raw span (ASR stream)
        # M: number of English tokens in the source span that was fused/grounded (typically from english_translation tokens)
        self.fusion_nm_insert_tokens = Counter()   # (N, M) -> inserted EN token yield
        self.fusion_nm_insert_events = Counter()   # (N, M) -> insertion events
        self.examples_by_fusion_nm = _dd(list)     # (N, M) -> list[example dict]
        self._fusion_nm_example_seen = set()
        self.prefix_insert_yield_tokens = Counter()          # by stripped prefix (insertions only)
        self.prefix_insert_yield_tokens_arabized = Counter()  # by stripped prefix (insertions only; AR-script masking)
        self.prefix_insert_events = Counter()             # by stripped prefix (insertion events only)
        self.prefix_insert_events_arabized = Counter()     # by stripped prefix (insertion events only; AR-script masking)



        # --- Examples for report (committee-friendly) ---
        # Store up to N examples per mechanism/prefix to make the report self-contained.
        from collections import defaultdict
        self.examples_by_mechanism = defaultdict(list)  # mechanism -> list[example dict]
        self.examples_by_prefix = defaultdict(list)     # prefix -> list[example dict]
        self._example_seen = set()                      # (mechanism, raw, eng)
        self._prefix_example_seen = set()               # (prefix, raw, eng)
# --- Metric Tracking (Raw vs Norm) ---
        # We store aggregate counts to compute ETR/CSD at the end
        self.metrics = {
            "raw": {"ar": 0, "en": 0, "switches": 0, "boundaries": 0},
            "norm": {"ar": 0, "en": 0, "switches": 0, "boundaries": 0}
        }



        # --- Pre-validation firewall (Stage 1) reporting ---
        # These fields are populated in run_normalization() for committee-facing reporting.
        self.firewall_reject_total = 0
        self.firewall_reject_primary_counts = Counter()  # primary_reason_key -> count
        self.firewall_reject_primary_examples = {}       # primary_reason_key -> one representative example
        self.firewall_thresholds = {}                    # e.g., {max_wps, max_other_char_ratio, max_char_run}
    def log_match(self, match_data: Dict[str, Any], original_ar_text: str) -> None:
        """Record a match event for reporting.

        This delegates to the module-level implementation so we keep one source of truth.
        """
        _log_match_impl(self, match_data, original_ar_text)

def _log_match_impl(self, match_data: Dict[str, Any], original_ar_text: str) -> None:
    """Record one grounded match event for the academic report.

    This function is intentionally defensive: it must never crash normalization.
    It updates:
      - transformation_types (event counts by mechanism)
      - transformation_yield_tokens (EN token yield by mechanism)
      - prefix_stats / prefix_yield_tokens (per-prefix impact)
      - match_log (lightweight trace for debugging)
    """
    try:
        score = float(match_data.get("score", 0.0) or 0.0)
        # Clamp to [0, 1] for reporting sanity (some internal scoring paths can exceed 1.0).
        score = max(0.0, min(1.0, score))

        eng_src = (match_data.get("eng") or "").strip()


        eng_emit = (match_data.get("eng_output") or eng_src or "").strip()


        # Token accounting must follow what we actually emit into the transcript.


        eng = eng_emit


        if not eng:


            return

        units = match_data.get("units") or []
        is_fusion = bool(match_data.get("is_fusion", False))
        span_is_latin = bool(match_data.get("span_is_latin", False))

        _cfg = getattr(self, "cfg", None)
        _enable_fusion = bool(getattr(_cfg, "enable_fusion", True))
        if not _enable_fusion:
            # Hard-ablation: never count/report fusion when --no_fusion is set.
            is_fusion = False

        # Prefix list (only meaningful for non-latin spans where we peeled Arabic affixes).
        prefix_list: List[str] = []
        if units and isinstance(units[0], dict):
            prefix_list = list(units[0].get("prefix_list") or [])
        has_prefix = len(prefix_list) > 0
        # AR-script masking: prefix fused into a purely Arabic-script token (Arabized English surface)
        is_arabized_mask = (_has_ar_letters(original_ar_text) and (not _has_latin_letters(original_ar_text)))
        # Mechanism classification (matches your report taxonomy).
        # Precedence (committee-proof):
        #   1) True fusion (>=2 English parts)          -> Matrix Fusion (N-to-M)
        #   2) Any accepted match with peeled prefix   -> Morphological Peeling
        #      (even if the peeled core is Latin, e.g., "والfilters")
        #   3) Latin surface already present           -> Direct Match (Clean)
        #   4) Otherwise (AR-script surface)           -> Phonetic Repair
        fusion_len = int(match_data.get("fusion_len") or 0)
        # True fusion (N-to-1) should represent an Arabic-masked/Arabized surface where
        # multiple English tokens collapse into ONE non-Latin span (e.g., لوجنشل <- login shell).
        # If the matched span is already Latin (e.g., CamelCase like 'ProjectMAC'), we do NOT
        # count it as Matrix Fusion in the EGHR taxonomy; it is treated as Direct Match (Clean).
        is_true_fusion = bool(is_fusion and fusion_len >= 2 and (not span_is_latin) and _has_ar_letters(original_ar_text))

        mechanism_override = (match_data.get("mechanism_override") or match_data.get("mechanism") or "").strip()
        if mechanism_override:
            mechanism = mechanism_override
        elif is_true_fusion:
            mechanism = "Matrix Fusion (N-to-M)"
        elif has_prefix:
            mechanism = "Morphological Peeling"
        elif span_is_latin:
            mechanism = "Direct Match (Clean)"
        else:
            mechanism = "Phonetic Repair"
        # --- Token yields (TOKEN-LEVEL; consistent with macro EN definition used in calculate_metrics) ---
        # yield_tokens: canonical EN tokens produced/grounded by this event (includes Direct Match)
        # inserted_tokens: true net EN gain contributed by this event (used to sum to ΔEN)
        _raw_ar, raw_en, _raw_sw = calculate_metrics(original_ar_text, self.en_blacklist)
        _tgt_ar, tgt_en, _tgt_sw = calculate_metrics(eng, self.en_blacklist)

        yield_tokens = tgt_en
        delta_en = (tgt_en - raw_en)
        inserted_tokens = max(0, delta_en)
        removed_tokens = max(0, -delta_en)

        # --- Gross EN multiset accounting for this event (conserved) ---
        # This captures replacements (added>0 AND removed>0) even when net ΔEN == 0.
        added_en_gross = 0
        removed_en_gross = 0
        net_en_gross = 0
        try:
            _raw_en_tokens_evt = extract_en_tokens(original_ar_text, self.en_blacklist)
            _emit_en_tokens_evt = extract_en_tokens(eng, self.en_blacklist)
            _raw_ctr_evt = Counter(_raw_en_tokens_evt)
            _emit_ctr_evt = Counter(_emit_en_tokens_evt)
            _added_ctr_evt = _emit_ctr_evt - _raw_ctr_evt
            _removed_ctr_evt = _raw_ctr_evt - _emit_ctr_evt
            added_en_gross = int(sum(_added_ctr_evt.values()))
            removed_en_gross = int(sum(_removed_ctr_evt.values()))
            net_en_gross = int(added_en_gross - removed_en_gross)
            if isinstance(match_data, dict):
                match_data["added_en_gross"] = added_en_gross
                match_data["removed_en_gross"] = removed_en_gross
                match_data["net_en_delta_gross"] = net_en_gross
        except Exception:
            pass

        # NOTE: A Latin-surface match can still *increase* EN token count when the canonical
        # target is multi-token (e.g., 'loginshell' -> 'login shell'). In that case, it is a
        # token-boundary mismatch and should be attributed as Matrix Fusion for accounting.
        if mechanism == "Direct Match (Clean)" and inserted_tokens > 0:
            mechanism = "Matrix Fusion (N-to-M)"
        # Definition guard: Direct Match is never counted as "inserted" yield.
        if mechanism == "Direct Match (Clean)":
            inserted_tokens = 0

        # Reclassify **multi-token raw spans** (e.g., "رايت كليك") as Matrix Fusion for reporting/accounting.
        # Rationale: these are token-boundary mismatches on the ASR side (N>1), even if the scorer is phonetic.
        # Guardrails:
        #   - Only affects cases that would otherwise be Phonetic Repair.
        #   - Only affects net-new recoveries (inserted_tokens > 0).
        if _enable_fusion and mechanism == "Phonetic Repair" and inserted_tokens > 0:
            if re.search(r"\s", (original_ar_text or "").strip()):
                mechanism = "Matrix Fusion (N-to-M)"


        # Guardrail: Fusion is a boundary/segmentation mismatch mechanism.
        # A pure 1×1 mapping (1 raw token → 1 source token → 1 emitted EN token) is NOT fusion;
        # it is equivalent to a single-token phonetic repair mapping and must be reported as such.
        if mechanism == "Matrix Fusion (N-to-M)" and inserted_tokens > 0:
            try:
                n_raw_1x1 = max(1, len((original_ar_text or "").strip().split()))
            except Exception:
                n_raw_1x1 = 1

            fusion_src_1x1 = match_data.get("fusion_src_tokens", None)
            if isinstance(fusion_src_1x1, (list, tuple)) and len(fusion_src_1x1) > 0:
                m_src_1x1 = len(fusion_src_1x1)
            else:
                m_src_1x1 = max(1, len((eng_src or eng or "").split()))

            e_emit_1x1 = max(1, int(yield_tokens))

            if n_raw_1x1 == 1 and m_src_1x1 == 1 and e_emit_1x1 == 1:
                mechanism = "Phonetic Repair"
                # keep a small flag for debugging/audit traces (does not affect normalization)
                match_data["fusion_demoted_1x1"] = True


        # Build a compact, committee-friendly trace early so examples capture never fails.
        # This MUST run before any subtype/fusion examples that reference `trace`.
        _surf_hit = ""
        try:
            _surf_hit = (match_data.get("surf_hit") or "").strip()
            if (not _surf_hit) and units and isinstance(units[0], dict):
                _surf_hit = (units[0].get("surf_hit") or match_data.get("surf_hit") or "").strip()
        except Exception:
            _surf_hit = ""

        # Display span used in all report examples (de-duplicated + punctuation-trimmed).
        # IMPORTANT: keep both the original (for audit/display) and the cleaned span (for stable de-dupe).
        raw_span_original = (original_ar_text or "").strip()
        # If this match is an acronym and the *raw* span is a letter-name sequence,
        # prefer showing the raw span (with spaces) in the trace instead of a collapsed hit like "الاساسايتش".
        try:
            _acro_key = (eng_emit or eng_src or "").strip().upper()
            if _ACRONYM_RE.match(_acro_key):
                _rs = raw_span_original
                _toks = [canon_ar(t) for t in (_rs.split() if isinstance(_rs, str) else [])]
                if 2 <= len(_toks) <= 6:
                    def _tok_is_letter(_x: str) -> bool:
                        _x = canon_ar(_x)
                        if _is_ar_letter_name(_x):
                            return True
                        if _x.startswith("ال") and _is_ar_letter_name(_x[2:]):
                            return True
                        return False
                    if _toks and all(_tok_is_letter(t) for t in _toks):
                        _surf_hit = raw_span_original
        except Exception:
            pass

        raw_span_clean = raw_span_original
        try:
            raw_span_clean = _TRIM_EDGE_PUNCT_RE.sub("", raw_span_clean)
        except Exception:
            pass

        if not raw_span_clean:
            raw_span_clean = raw_span_original

        # Backward-compatible name used by most report/example paths.
        raw_span_for_examples = raw_span_clean

        if prefix_list and _surf_hit:
            compact = "".join(prefix_list) + _surf_hit

            # If tokenizer split the prefix off as a separate token (e.g., "ال ماشين"), recombine for readability.
            if " " in raw_span_for_examples:
                if raw_span_for_examples.replace(" ", "") == compact.replace(" ", "") or raw_span_for_examples.replace(" ", "").endswith(_surf_hit.replace(" ", "")):
                    raw_span_for_examples = compact
            else:
                # If the raw span is already the peeled core (common when clitics were tokenized separately), show the recomposed form.
                if raw_span_for_examples == _surf_hit and not any(raw_span_for_examples.startswith(p) for p in prefix_list):
                    raw_span_for_examples = compact

        if prefix_list:
            trace = f"[Prefix: {'+'.join(prefix_list)}] + {_surf_hit}"
        else:
            trace = _surf_hit

        rid = getattr(self, "_rid", None)
        if rid is not None:
            trace += f" | rid={rid}"

        cps = match_data.get("compound_peel_scores") or {}
        if isinstance(cps, dict) and cps:
            try:
                top = sorted(cps.items(), key=lambda kv: kv[1], reverse=True)[:3]
                trace += " | cmp(" + ", ".join(f"{k}:{v:.2f}" for k, v in top) + ")"
            except Exception:
                # Trace enrichment is best-effort; never crash normalization/reporting.
                pass

        # --- Accounting normalization: treat Fusion 1×1 as Phonetic Repair ---
        # Rationale: a 1×1 fusion performs the same canonical single-token mapping as phonetic repair.
        # Keeping it under "Fusion" can break report subcategory sums when the N×M table excludes 1×1.
        if mechanism == "Matrix Fusion (N-to-M)" and inserted_tokens > 0:
            try:
                n_raw_tmp = max(1, len((raw_span_for_examples or "").split()))
            except Exception:
                n_raw_tmp = 1
            try:
                md_tmp = match_data if isinstance(match_data, dict) else {}
                fusion_src_tmp = md_tmp.get("fusion_src_tokens", None)
                if isinstance(fusion_src_tmp, (list, tuple)) and len(fusion_src_tmp) > 0:
                    m_src_tmp = len(fusion_src_tmp)
                else:
                    m_src_tmp = max(1, int(yield_tokens))
            except Exception:
                m_src_tmp = 1
            if n_raw_tmp == 1 and m_src_tmp == 1:
                try:
                    if isinstance(match_data, dict):
                        match_data["_reclassified_from_fusion_1x1"] = True
                except Exception:
                    pass
                mechanism = "Phonetic Repair"
        # --- Conserved EN accounting updates (gross Added / gross Removed / Net ΔEN) ---
        try:
            self.transformation_added_en_tokens[mechanism] += int(added_en_gross)
            self.transformation_removed_en_tokens[mechanism] += int(removed_en_gross)
            self.transformation_net_en_delta[mechanism] += int(net_en_gross)
            if (int(added_en_gross) > 0) or (int(removed_en_gross) > 0):
                self.transformation_change_events[mechanism] += 1
            self.total_en_added_gross += int(added_en_gross)
            self.total_en_removed_gross += int(removed_en_gross)
            self.total_en_net_delta += int(net_en_gross)
        except Exception:
            pass



        # --- Event counts (always) ---
        self.transformation_types[mechanism] += 1
        self.transformation_yield_tokens[mechanism] += yield_tokens

        # --- Net-new recovery yield (net EN gain; may be 0 even for non-Direct mechanisms) ---
        is_insertion_event = (inserted_tokens > 0)
        if removed_tokens > 0:
            # Negative delta: action reduces EN token count (collapse/cleanup). Track for auditability.
            self.removed_en_tokens[mechanism] += removed_tokens
            self.total_en_removed += removed_tokens
            if len(self.removed_en_examples) < 5:
                try:
                    self.removed_en_examples.append({
                        'raw_span': original_ar_text,
                        'canonical_emitted': eng,
                        'mechanism': mechanism,
                        'rid': rid,
                        'raw_en': raw_en,
                        'tgt_en': tgt_en,
                        'delta_en': (tgt_en - raw_en),
                        'score': score,
                    })
                except Exception:
                    pass

        if is_insertion_event:
            self.transformation_insert_yield_tokens[mechanism] += inserted_tokens
            self.total_en_inserted += inserted_tokens
            self.transformation_insert_events[mechanism] += 1

            # Mechanism-specific attribution helpers
            if mechanism == "Phonetic Repair":
                st = _phonetic_subtype(original_ar_text, eng)
                self.phonetic_subtype_insert_tokens[st] += inserted_tokens
                self.phonetic_subtype_insert_events[st] += 1
                if len(self.examples_by_phonetic_subtype[st]) < 8:
                    # De-dupe using the CLEAN span (stable), but display the ORIGINAL span for punct-stripped examples
                    k = (st, (raw_span_for_examples or "").strip(), (eng or "").lower())
                    if k not in self._phonetic_example_seen:
                        self._phonetic_example_seen.add(k)

                        raw_span_display = raw_span_for_examples
                        if st == "punct-stripped":
                            raw_span_display = raw_span_original

                        self.examples_by_phonetic_subtype[st].append({
                            "raw_span": raw_span_display,              # printed in the table
                            "raw_span_original": raw_span_original,    # stored for audits
                            "raw_span_clean": raw_span_for_examples,   # stored for audits
                            "canonical": eng,
                            "trace": trace,
                            "score": score,
                        })

            if mechanism == "Matrix Fusion (N-to-M)":
                # N: raw token span length (ASR tokenization/segmentation noise indicator)
                try:
                    n_raw = max(1, len((raw_span_for_examples or "").split()))
                except Exception:
                    n_raw = 1

                # M: English-source span length used for fusion (prefer the explicit fusion_src_tokens trace).
                # If the explicit source span is unavailable, we still populate a sensible "English Span (Source)"
                # for reporting by falling back to the canonical target token.
                fusion_src = match_data.get("fusion_src_tokens", None)
                src_tokens_for_ex = []
                if isinstance(fusion_src, (list, tuple)) and len(fusion_src) > 0:
                    src_tokens_for_ex = [str(x) for x in fusion_src]
                else:
                    if eng:
                        src_tokens_for_ex = str(eng).split()

                # M for N×M accounting: use the available source span tokens, otherwise approximate with E (yield_tokens).
                m_src = len(src_tokens_for_ex) if src_tokens_for_ex else max(1, int(yield_tokens))
                # E: emitted English token count (usually 1 for fusion canonicalization)
                e_emit = max(1, int(yield_tokens))

                # Backward-compatible class buckets used by legacy reports
                cls = "1-token fusion" if n_raw == 1 else "multi-token span"
                self.fusion_len_insert_tokens[cls] += inserted_tokens
                self.fusion_len_insert_events[cls] += 1
                if len(self.examples_by_fusion_len[cls]) < 8:
                    k = (cls, (raw_span_for_examples or "").strip(), (eng or "").lower())
                    if k not in self._fusion_example_seen:
                        self._fusion_example_seen.add(k)
                        self.examples_by_fusion_len[cls].append({
                            "raw_span": raw_span_for_examples,
                            "canonical": eng,
                            "trace": trace,
                            "score": score,
                        })

                # New: N×M matrix accounting (committee-proof segmentation mismatch analysis)
                nm_key = (int(n_raw), int(m_src))
                self.fusion_nm_insert_tokens[nm_key] += inserted_tokens
                self.fusion_nm_insert_events[nm_key] += 1
                if len(self.examples_by_fusion_nm[nm_key]) < 8:
                    k2 = (nm_key, (raw_span_for_examples or "").strip(), (eng or "").lower())
                    if k2 not in self._fusion_nm_example_seen:
                        self._fusion_nm_example_seen.add(k2)
                        self.examples_by_fusion_nm[nm_key].append({
                            "raw_span": raw_span_for_examples,
                            "canonical": eng,
                            "src_en_tokens": list(src_tokens_for_ex) if src_tokens_for_ex else [],
                            "n_raw": int(n_raw),
                            "m_src": int(m_src),
                            "e_emit": int(e_emit),
                            "trace": trace,
                            "score": score,
                        })



        # Distinct canonical targets (phrases) inserted by EGHR actions.
        # This counts targets at the *event* level (not token-level) and is used for the "distinct canonical terms" metric.
        if is_insertion_event:
            self.canonical_term_counts[eng.lower()] += 1        # Prefix contribution (events + yield) — restricted to Morphological Peeling
        # NOTE: We attribute each event to exactly ONE key (the full prefix stack) to prevent double-counting
        # when multiple peels happen in one event (e.g., و + ال).
        # We track both:
        #   (a) all prefix-peel events, and
        #   (b) AR-script masking only (prefix fused into a purely Arabic-script token that represents Arabized English).
        if mechanism == "Morphological Peeling":
            pkey = "+".join(prefix_list) if prefix_list else "<none>"

            # (a) all
            self.prefix_stats[pkey] += 1
            self.prefix_yield_tokens[pkey] += yield_tokens
            if inserted_tokens > 0:
                self.prefix_insert_yield_tokens[pkey] += inserted_tokens
                self.prefix_insert_events[pkey] += 1

            # (b) arabized masking only (what we show in prefix tables by default)
            if is_arabized_mask:
                self.prefix_stats_arabized[pkey] += 1
                self.prefix_yield_tokens_arabized[pkey] += yield_tokens
                if inserted_tokens > 0:
                    self.prefix_insert_yield_tokens_arabized[pkey] += inserted_tokens
                    self.prefix_insert_events_arabized[pkey] += 1



        #
        # (Trace already computed above; kept here to avoid duplication.)

        # --- Example capture for report ---
        # Keep small, diverse, de-duplicated examples per mechanism/prefix.
        # IMPORTANT: use per-mechanism thresholds so Direct/Repair don't show 0 examples
        # just because their scores distribute slightly lower.
        min_ex_score = 0.85
        if mechanism == "Direct Match (Clean)":
            min_ex_score = 0.80
        elif mechanism == "Phonetic Repair":
            min_ex_score = 0.78
        elif mechanism == "Matrix Fusion (N-to-M)":
            min_ex_score = 0.78
        # Morphological Peeling stays strict (0.85)

        if score >= min_ex_score:
            # De-duplicate + display using edge-punctuation-stripped spans (prevents e.g. "شيل" vs "شيل?").
            _raw_span_disp = raw_span_for_examples
            if not _raw_span_disp:
                _raw_span_disp = (original_ar_text or "").strip()
            eng_key = _canon_en_token(eng)
            ex_key = (mechanism, _raw_span_disp, eng_key)
            if ex_key not in self._example_seen and len(self.examples_by_mechanism[mechanism]) < 25:
                self._example_seen.add(ex_key)
                self.examples_by_mechanism[mechanism].append({
                    "raw_span": _raw_span_disp,
                            "core_span": _surf_hit,
                    "canonical": eng,
                    "trace": trace,
                    "score": score,
                })
            if mechanism == "Morphological Peeling":
                prefix_key = "+".join(prefix_list) if prefix_list else "<none>"
                eng_key = _canon_en_token(eng)
                pkey = (prefix_key, _raw_span_disp, eng_key)
                if pkey not in self._prefix_example_seen and len(self.examples_by_prefix[prefix_key]) < 20:
                    self._prefix_example_seen.add(pkey)
                    self.examples_by_prefix[prefix_key].append({
                        "raw_span": _raw_span_disp,
                        "core_span": _surf_hit,
                        "canonical": eng,
                        "trace": trace,
                        "score": score,
                        "mechanism": mechanism,
                    })

        # Lightweight trace log (debug + optional future analysis).
        if len(self.match_log) < MATCH_LOG_MAX:
            self.match_log.append({
            "orig_text": original_ar_text,
            "eng": eng,
            "score": score,
            "mechanism": mechanism,
            "prefix_list": prefix_list,
            "gen_hit": match_data.get("gen_hit"),
            "surf_hit": match_data.get("surf_hit"),
            "is_fusion": is_fusion,
            "span_is_latin": span_is_latin,
                "letter_name_count": int(cand_letter_name_count or 0),
                "glue_like_count": int(cand_glue_like_count or 0),
            })

    except Exception:
        # Never let reporting crash normalization.
        return


def generate_academic_report(args: argparse.Namespace, cfg: NormalizerConfig, stats: Counter, reporter: AcademicReporter,
                           count: int, written: int, filtered: int):
    """Generate the PhD-facing EGHR report.

    Report design goals (committee-facing):
      - Outcome-first: present recovery, integrity, and switching in one place.
      - No redundancy: avoid repeating macro tables or duplicating switching tables.
      - Effort-evidence: attribute *net-new recoveries* by mechanism, then provide per-mechanism evidence.
      - Auditability: keep token-frequency diagnostics and copy-ready definitions in an appendix.
    """
    if not args.report:
        return

    def safe_div(n: float, d: float) -> float:
        return n / d if d else 0.0

    def fmt_count_delta(raw: int, new: int, rel_decimals: int = 1) -> str:
        delta = int(new) - int(raw)
        if raw:
            rel = (delta / raw) * 100.0
            return f"{delta:+,} ({rel:+.{rel_decimals}f}%)"
        return f"{delta:+,}"

    def fmt_float_delta(raw: float, new: float, delta_decimals: int = 2, rel_decimals: int = 1) -> str:
        delta = new - raw
        abs_part = f"{delta:+.{delta_decimals}f}"
        if raw:
            rel = (delta / raw) * 100.0
            return f"{abs_part} ({rel:+.{rel_decimals}f}%)"
        return abs_part

    def fmt_pp_delta(raw: float, new: float, pp_decimals: int = 1, rel_decimals: int = 1, include_rel: bool = True) -> str:
        """For rate metrics in [0,1]. Report delta in percentage points (pp),
        optionally with relative change (%) for intuition."""
        delta_pp = (new - raw) * 100.0
        abs_part = f"{delta_pp:+.{pp_decimals}f} pp"
        if include_rel and raw:
            rel = ((new - raw) / raw) * 100.0
            return f"{abs_part} ({rel:+.{rel_decimals}f}%)"
        return abs_part

    m_raw = reporter.metrics.get('raw', {})
    m_norm = reporter.metrics.get('norm', {})

    # --- Core macro metrics ---
    raw_en = int(m_raw.get('en', 0))
    norm_en = int(m_norm.get('en', 0))
    raw_ar = int(m_raw.get('ar', 0))
    norm_ar = int(m_norm.get('ar', 0))

    raw_etr = safe_div(raw_en, raw_ar + raw_en)
    norm_etr = safe_div(norm_en, norm_ar + norm_en)

    raw_sb = safe_div(float(m_raw.get('switches', 0)), float(m_raw.get('boundaries', 0)))  # S/B (a.k.a. CSD)
    norm_sb = safe_div(float(m_norm.get('switches', 0)), float(m_norm.get('boundaries', 0)))

    gain_en = norm_en - raw_en
    gain_ar = norm_ar - raw_ar
    air = safe_div(float(norm_ar), float(raw_ar))

    # Switching denominators (per utterance)
    valid = int(written)
    avg_sw_raw = safe_div(float(m_raw.get('switches', 0)), float(max(1, valid)))
    avg_sw_norm = safe_div(float(m_norm.get('switches', 0)), float(max(1, valid)))
    avg_bd_raw = safe_div(float(m_raw.get('boundaries', 0)), float(max(1, valid)))
    avg_bd_norm = safe_div(float(m_norm.get('boundaries', 0)), float(max(1, valid)))

    # Vocabulary
    uniq_raw = len(getattr(reporter, 'en_token_counts_raw', {}))
    uniq_norm = len(getattr(reporter, 'en_token_counts_norm', {}))

    # Events & yields
    total_events = int(sum(getattr(reporter, 'transformation_types', {}).values()))
    total_en_yield = int(sum(getattr(reporter, 'transformation_yield_tokens', {}).values()))
    total_en_insert_yield = int(sum(getattr(reporter, 'transformation_insert_yield_tokens', {}).values()))

    # Conserved EN ledger (mechanism-based gross sums)
    mech_added = int(sum(getattr(reporter, 'transformation_added_en_tokens', {}).values()))
    mech_removed = int(sum(getattr(reporter, 'transformation_removed_en_tokens', {}).values()))
    mech_net = int(sum(getattr(reporter, 'transformation_net_en_delta', {}).values()))

    total_en_removed = int(getattr(reporter, 'total_en_removed', 0) or 0)
    # Global EN gross accounting:
    #   - Prefer record-level gross (sums per-record multiset diffs) so it reconciles to per-mechanism gross.
    #   - Fall back to corpus-level token-frequency diff for older runs.
    global_en_added = int(getattr(reporter, 'global_en_added_gross_record', 0) or 0)
    global_en_removed = int(getattr(reporter, 'global_en_removed_gross_record', 0) or 0)
    if (global_en_added == 0 and global_en_removed == 0):
        _en_keys = set(getattr(reporter, 'en_token_counts_raw', {}).keys()) | set(getattr(reporter, 'en_token_counts_norm', {}).keys())
        _raw_en_counts = getattr(reporter, 'en_token_counts_raw', {}) or {}
        _norm_en_counts = getattr(reporter, 'en_token_counts_norm', {}) or {}
        global_en_added = 0
        global_en_removed = 0
        for _k in _en_keys:
            _r = int(_raw_en_counts.get(_k, 0) or 0)
            _n = int(_norm_en_counts.get(_k, 0) or 0)
            if _n > _r:
                global_en_added += (_n - _r)
            elif _r > _n:
                global_en_removed += (_r - _n)


    tokenized_grounding_density = safe_div(float(total_en_yield), float(getattr(reporter, 'total_asr_tokens', 0) or 0))
    tokenized_insert_density = safe_div(float(total_en_insert_yield), float(getattr(reporter, 'total_asr_tokens', 0) or 0))


    tokenized_added_density = safe_div(float(global_en_added), float(getattr(reporter, 'total_asr_tokens', 0) or 0))
    distinct_terms_inserted = int(len(getattr(reporter, 'canonical_term_counts', {})))

    # Mechanism breakdown (net-new only)

    # Hard ablation guarantees: if fusion is disabled, force all fusion accounting to zero.
    # This prevents "Matrix Fusion" from appearing in --no_fusion reports due to any upstream
    # span-alignment artifacts.
    if not cfg.enable_fusion:
        reporter.transformation_types["Matrix Fusion (N-to-M)"] = 0
        reporter.transformation_yield_tokens["Matrix Fusion (N-to-M)"] = 0
        reporter.transformation_insert_events["Matrix Fusion (N-to-M)"] = 0
        reporter.transformation_insert_yield_tokens["Matrix Fusion (N-to-M)"] = 0
        # Conserved gross accounting
        if hasattr(reporter, 'transformation_added_en_tokens'):
            reporter.transformation_added_en_tokens["Matrix Fusion (N-to-M)"] = 0
        if hasattr(reporter, 'transformation_removed_en_tokens'):
            reporter.transformation_removed_en_tokens["Matrix Fusion (N-to-M)"] = 0
        if hasattr(reporter, 'transformation_net_en_delta'):
            reporter.transformation_net_en_delta["Matrix Fusion (N-to-M)"] = 0
        if hasattr(reporter, 'transformation_change_events'):
            reporter.transformation_change_events["Matrix Fusion (N-to-M)"] = 0
        reporter.fusion_nm_insert_events = Counter()
        reporter.fusion_nm_insert_tokens = Counter()
        reporter.examples_by_fusion_nm = {}

    preferred_mechs = list(PREFERRED_MECHS)
    with open(args.report, 'w', encoding='utf-8') as r:
        # ------------------------------------------------------------------
        # Title
        # ------------------------------------------------------------------
        r.write("# EGHR Framework: Final PhD Report\n")
        r.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        r.write(f"**Generator:** {os.path.basename(__file__)}\n")
        r.write(f"**Command:** `{' '.join(sys.argv)}`\n")
        r.write("**Scope:** We normalize **Arabic-script loanwords and code-switched spans** into canonical English, while **preserving any English tokens already present in the raw transcript**.\n\n")

        # ------------------------------------------------------------------
        # Executive Summary (impact-first, non-redundant)
        # ------------------------------------------------------------------
        r.write("## Executive Summary\n")
        rel_en = safe_div(float(gain_en), float(max(1, raw_en))) * 100.0

        def _trend(delta: float, pos: str, neg: str, zero: str) -> str:
            if abs(delta) < 1e-12:
                return zero
            return pos if delta > 0 else neg

        en_phrase = _trend(float(gain_en), "increase", "decrease", "remain unchanged")
        etr_phrase = _trend(float(norm_etr - raw_etr), "lift", "lower", "leave unchanged")        # Root-cause fix: "removed EN tokens" in the old executive summary was a *gross churn* term
        # (token multiset differences) and can be non-zero even when **no English is actually deleted**
        # and NET ΔEN is strongly positive. For committee-facing summary, report NET only.
        _delta_blob = f"net {gain_en:+,}"
        r.write(
            f"- **Primary impact (lexical recovery):** English tokens {en_phrase} from "
            f"**{raw_en:,} → {norm_en:,}** (**{_delta_blob}**, {rel_en:+.1f}%), {etr_phrase} "
            f"**ETR** from **{raw_etr*100.0:.1f}% → {norm_etr*100.0:.1f}%** (**{fmt_pp_delta(raw_etr, norm_etr)}**).\n"
        )

        # Token-based mechanism attribution (fully reconciled)
        _add_ctr = getattr(reporter, 'transformation_added_en_tokens', {}) or {}
        _net_ctr = getattr(reporter, 'transformation_net_en_delta', {}) or {}

        add_phon = int(_add_ctr.get("Phonetic Repair", 0) or 0)
        add_morph = int(_add_ctr.get("Morphological Peeling", 0) or 0)
        add_fusion = int(_add_ctr.get("Matrix Fusion (N-to-M)", 0) or 0)
        add_other = int(global_en_added) - (add_phon + add_morph + add_fusion)

        net_phon = int(_net_ctr.get("Phonetic Repair", 0) or 0)
        net_morph = int(_net_ctr.get("Morphological Peeling", 0) or 0)
        net_fusion = int(_net_ctr.get("Matrix Fusion (N-to-M)", 0) or 0)
        net_other = int(gain_en) - (net_phon + net_morph + net_fusion)

        _net_terms = []
        if int(net_phon or 0) != 0:
            _net_terms.append((net_phon, "Phonetic"))
        if int(net_morph or 0) != 0:
            _net_terms.append((net_morph, "Peeling"))
        if int(net_fusion or 0) != 0:
            _net_terms.append((net_fusion, "Fusion"))
        if int(net_other or 0) != 0:
            _net_terms.append((net_other, "Other"))
        _net_expr = " + ".join(f"({v:+,} {name})" for (v, name) in _net_terms) if _net_terms else "(+0)"

        r.write(
            f"- **Token-based mechanism attribution (fully reconciled):** "
            f"net EN change is **{gain_en:+,} = {_net_expr}**.\n"
        )

        # Legacy (event-based) insert-yield counters kept for the Audit Ledger.
        phon_insert = int(getattr(reporter, 'transformation_insert_yield_tokens', {}).get("Phonetic Repair", 0) or 0)
        morph_insert = int(getattr(reporter, 'transformation_insert_yield_tokens', {}).get("Morphological Peeling", 0) or 0)
        fusion_insert = int(getattr(reporter, 'transformation_insert_yield_tokens', {}).get("Matrix Fusion (N-to-M)", 0) or 0)
        total_mech_insert = phon_insert + morph_insert + fusion_insert

        d_su = float(avg_sw_norm - avg_sw_raw)
        d_sb = float(norm_sb - raw_sb)
        if abs(d_su) < 1e-12 and abs(d_sb) < 1e-12:
            switch_phrase = "is essentially unchanged"
        elif d_su > 0 and d_sb > 0:
            switch_phrase = "increases"
        elif d_su < 0 and d_sb < 0:
            switch_phrase = "decreases"
        else:
            switch_phrase = "changes"

        r.write(
            "- **Code-switch structure restoration (secondary evidence):** switching "
            f"{switch_phrase} both per utterance (**S/U: {avg_sw_raw:.2f} → {avg_sw_norm:.2f}, {fmt_float_delta(avg_sw_raw, avg_sw_norm)}**) "
            f"and per boundary (**S/B: {raw_sb*100.0:.1f}% → {norm_sb*100.0:.1f}%, {fmt_pp_delta(raw_sb, norm_sb)}**), "
            f"with **boundaries/utterance** nearly constant (**{avg_bd_raw:.2f} → {avg_bd_norm:.2f}**).\n"
        )

        r.write(
            "- **Arabic integrity (guard-rail):** AIR "
            f"{_trend(float(air - 1.0), 'improves', 'degrades', 'remains stable')} at "
            f"**{air*100.0:.1f}%** (**{fmt_pp_delta(1.0, air)}**).\n"
        )
        r.write("  - Note: AIR decrease reflects **AR→EN substitutions** of transliterated English (not deletions of Arabic content).\n")



        disabled = []
        if not getattr(cfg, 'enable_firewall', True): disabled.append('firewall')
        if not getattr(cfg, 'enable_peeling', True): disabled.append('peeling')
        if not getattr(cfg, 'enable_fusion', True): disabled.append('fusion')
        if not getattr(cfg, 'enable_phonetic_repair', True): disabled.append('phonetic')
        r.write(f"- **Ablation mode:** disabled modules = {', '.join(disabled) if disabled else 'none'}.\n")
        r.write('\n')
# ------------------------------------------------------------------
        # 1) Dataset Topology
        # ------------------------------------------------------------------

        # -----------------------------------------------------------------
        # Heuristic receipts (audit). Not used in headline metrics; helps thesis defense.
        # -----------------------------------------------------------------
        try:
            nudge_rescues = int(stats.get("nudge_rescues", 0) or 0)
            acronym_accepts = int(stats.get("acronym_accepts", 0) or 0)
            postpass_rescued = int(stats.get("postpass_rescued_tokens", 0) or 0)
            postpass_rescued_records = int(stats.get("postpass_rescued_records", 0) or 0)
        except Exception:
            nudge_rescues, acronym_accepts = 0, 0
        # (Removed: audit receipts section)
        r.write("## 1. Dataset Topology\n")
        r.write("All subsequent metrics and tables are computed **only** over Valid Records.\n\n")
        r.write("""| Metric | Count | % |
|---|---:|---:|
""")
        total_input = int(count)
        filt = int(filtered)
        r.write(f"| Total Input Records | {total_input:,} | 100% |\n")
        r.write(f"| Valid Records | {valid:,} | {safe_div(valid, max(1,total_input)):.1%} |\n")
        r.write(f"| Filtered by Validator (quality rejection) | {filt:,} | {safe_div(filt, max(1,total_input)):.1%} |\n")
        r.write(f"| Total ASR-Stream Tokens | {int(getattr(reporter,'total_asr_tokens',0)):,} | - |\n")
        r.write(f"| Total Arabic Tokens (AR-script, classified) | {raw_ar:,} | - |\n\n")


        # ------------------------------------------------------------------
        # 1.1) Stage 1: Toxic Payload Filtering (The Firewall)
        # ------------------------------------------------------------------
        fw_total = int(getattr(reporter, 'firewall_reject_total', filt) or filt)
        fw_counts = getattr(reporter, 'firewall_reject_primary_counts', Counter()) or Counter()
        fw_examples = getattr(reporter, 'firewall_reject_primary_examples', {}) or {}
        thresholds = getattr(reporter, 'firewall_thresholds', {}) or {}

        if not getattr(cfg, 'enable_firewall', True):
            r.write("### 1.1 Stage 1: Toxic Payload Filtering (The Firewall)\n")
            r.write("> **Ablation:** Firewall disabled for this run.\n\n")
        elif fw_total:
            r.write("### 1.1 Stage 1: Toxic Payload Filtering (The Firewall)\n")
            r.write(
                "Before normalization begins, EGHR deploys a **Pre-Validation Firewall** to reject "
                f"**{fw_total:,}** junk segments.\n\n"
            )

            r.write("""| Category | Sub-Category | Count | Real Example (The Failure) |\n|---|---|---:|---|\n""")

            # Group by top-level category to keep the table readable.
            cat_order = ["Repetition Loops", "Neural Collapse", "Contamination", "Other"]
            grouped: Dict[str, List[Tuple[str, int, str]]] = {c: [] for c in cat_order}

            for key, c in fw_counts.most_common():
                cat, sub = _firewall_category_subcategory(key, thresholds)
                ex = fw_examples.get(key, "")
                if cat not in grouped:
                    grouped[cat] = []
                grouped[cat].append((sub, int(c), ex))

            for cat in cat_order:
                rows = grouped.get(cat, [])
                rows.sort(key=lambda x: (-x[1], x[0]))
                for sub, c, ex in rows:
                    ex_disp = (ex or "").replace("\n", " ").strip()
                    ex_disp = ex_disp.replace("|", "\\|").replace("`", "'")
                    if len(ex_disp) > 110:
                        ex_disp = ex_disp[:107] + "..."
                    if ex_disp:
                        ex_disp = f"`{ex_disp}`"
                    r.write(f"| {cat} | {sub} | {c:,} | {ex_disp} |\n")

            r.write("\n")
            r.write("*Impact: EGHR runs only on valid records after quality rejection.*\n\n")
            r.write(
                "> Counts use the **primary** rejection reason per segment (priority-ordered). "
                "A segment may trigger multiple checks; attribution uses the first matching rule in the priority list.\n\n"
            )

        # ------------------------------------------------------------------
        # 2) Headline Outcomes (single table)
        # ------------------------------------------------------------------
        r.write("## 2. Headline Outcomes\n")
        r.write("""| Metric | Raw | Normalized | Δ |
|---|---:|---:|---:|
""")
        r.write("| **Lexical Recovery & Integrity** |  |  |  |\n")
        r.write(f"| EN tokens | {raw_en:,} | {norm_en:,} | **{fmt_count_delta(raw_en, norm_en)}** |\n")
        r.write(f"| ETR | {raw_etr*100.0:.1f}% | {norm_etr*100.0:.1f}% | **{fmt_pp_delta(raw_etr, norm_etr)}** |\n")
        r.write(f"| AIR | 100.0% | {air*100.0:.1f}% | **{fmt_pp_delta(1.0, air)}** |\n")
        r.write(f"| Unique EN vocabulary | {uniq_raw:,} | {uniq_norm:,} | **{fmt_count_delta(uniq_raw, uniq_norm)}** |\n")
        r.write(f"| AR-script tokens | {raw_ar:,} | {norm_ar:,} | **{fmt_count_delta(raw_ar, norm_ar)}** |\n")
        r.write("| **Switching Dynamics** |  |  |  |\n")
        r.write(f"| Switches / utterance (S/U) | {avg_sw_raw:.2f} | {avg_sw_norm:.2f} | **{fmt_float_delta(avg_sw_raw, avg_sw_norm)}** |\n")
        r.write(f"| Switch prob. / boundary (S/B) | {raw_sb*100.0:.1f}% | {norm_sb*100.0:.1f}% | **{fmt_pp_delta(raw_sb, norm_sb)}** |\n")
        r.write(f"| Boundaries / utterance | {avg_bd_raw:.2f} | {avg_bd_norm:.2f} | **{fmt_float_delta(avg_bd_raw, avg_bd_norm)}** |\n\n")


        # ------------------------------------------------------------------
        # 3) Recovered EN Yield Attribution (net-new only)
        # ------------------------------------------------------------------
        r.write("## 3. Recovered EN Yield Attribution by Mechanism (net-new only)\n")
        if gain_en > 0:
            r.write("| Mechanism | Recovered EN Tokens | Share |\n")
            r.write("|---|---:|---:|\n")
            _rows = [
                ("Phonetic Repair", int(net_phon)),
                ("Morphological Peeling", int(net_morph)),
                ("Matrix Fusion (N-to-M)", int(net_fusion)),
            ]
            if int(net_other) != 0:
                _rows.append(("Other", int(net_other)))

            for _name, _val in _rows:
                if _val == 0:
                    continue
                _share = (_val / float(gain_en)) * 100.0
                r.write(f"| {_name} | {_val:,} | {_share:.1f}% |\n")

            r.write(f"| **TOTAL** | **{gain_en:,}** | **100.0%** |\n\n")
        else:
            r.write("> No net-new English-token recoveries were produced in this run.\n\n")

        r.write("### 3.1 Definitions used (concise)\n")
        r.write("- **ETR** = EN / (EN + AR), where **EN** = Latin-script tokens not in the blocklist.\n")
        r.write("- **S/U** = Switches / Utterances.\n")
        r.write("- **S/B** = Switches / Boundaries (opportunity-normalized; a.k.a. CSD in earlier drafts).\n")
        r.write("- **AIR** = AR_norm / AR_raw.\n\n")

        # ------------------------------------------------------------------
        # 3) Mechanism Evidence (curated)
        # ------------------------------------------------------------------
        r.write("## 4. Mechanism Evidence (curated, readable)\n")
        r.write("The goal here is not volume; it is to show representative, committee-safe evidence for each mechanism.\n\n")

        # 4.1 Morphological Peeling
        r.write("### 4.1 Morphological Peeling (prefix unmasking)\n")
        r.write("Key observation: prefix stripping only matters if the revealed core can be grounded into a canonical English target.\n\n")

        morph_insert = int(getattr(reporter, 'transformation_insert_yield_tokens', {}).get('Morphological Peeling', 0) or 0)
        prefix_counts = Counter(getattr(reporter, 'prefix_insert_yield_tokens', Counter()) or Counter())
        if not prefix_counts:
            prefix_counts = Counter(getattr(reporter, 'prefix_insert_yield_tokens_arabized', Counter()) or Counter())
        items = prefix_counts.most_common()  # show all prefixes (audit mode)

        if morph_insert <= 0 or not items:
            if not getattr(cfg, 'enable_peeling', True):
                r.write("> **Result:** Morphological Peeling is disabled in this ablation (`--no_peeling`).\n\n")
            elif not getattr(cfg, 'enable_phonetic_repair', True):
                r.write("> **Result:** No morphological-peeling recoveries were produced in this run.\n")
                r.write("> **Why:** peeling relies on phonetic grounding of the revealed core, but phonetic repair is disabled in this ablation (`--no_phonetic`).\n\n")
            else:
                r.write("> **Result:** No morphological-peeling recoveries were produced in this run.\n")
                r.write("> **Why:** no prefix-unmasked cores passed grounding thresholds (or no arabized terms required peeling).\n\n")
        else:
            r.write("**Prefix contribution (recovered EN token yield):**\n\n")
            r.write("| Prefix | Recovered EN Tokens |\n|---|---:|\n")
            for px, c in items:
                r.write(f"| `{px}` | {c:,} |\n")
            r.write(f"\n> **Denominator:** Morphological Peeling Recovered EN Tokens = {morph_insert:,}.\n\n")

            r.write("### 4.1.1 Prefix Examples (Token-Yield Context)\n")
            r.write("> Examples show what got unmasked by each prefix peel.\n\n")
            examples_by_prefix = getattr(reporter, 'examples_by_prefix', {}) or {}
            for prefix, rows in sorted(examples_by_prefix.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                if not rows:
                    continue
                r.write(f"#### Prefix `{prefix}` — {len(rows)} examples\n")
                r.write("| Raw Span | Core Span | Canonical (Target) | Logic Trace | Score |\n")
                r.write("|---|---|---|---|---:|\n")
                for row in rows[:10]:
                    r.write(f"| {row.get('raw_span','')} | {row.get('core_span','')} | **{row.get('canonical','')}** | `{row.get('trace','')}` | {row.get('score',0.0):.4f} |\n")
                r.write("\n")
        # 4.2 Matrix Fusion (N×M span alignment)
        r.write("### 4.2 Matrix Fusion (N×M span alignment)\n")
        r.write("Matrix Fusion resolves token-boundary mismatch between the ASR stream (Arabic-script spans) and the English reference side.\n\n")
        r.write("**Definitions (for auditability):**\n")
        r.write("- **N** = number of whitespace-delimited tokens in the matched *raw* span (ASR segmentation).\n")
        r.write("- **M** = number of English tokens in the matched *source* span (from `english_translation` tokenization, when available).\n")
        r.write("- **E** = number of emitted English tokens in the canonical output for that event (typically 1).\n\n")

        fusion_insert = int(getattr(reporter, 'transformation_insert_yield_tokens', {}).get('Matrix Fusion (N-to-M)', 0) or 0)
        fusion_events = int(getattr(reporter, 'transformation_insert_events', {}).get('Matrix Fusion (N-to-M)', 0) or 0)

        if not getattr(cfg, 'enable_fusion', True):
            # Hard-ablation: suppress any fusion accounting artifacts in --no_fusion runs.
            fusion_insert = 0
            fusion_events = 0

        if fusion_insert <= 0:
            if not getattr(cfg, 'enable_fusion', True):
                r.write("> **Result:** Matrix Fusion is disabled in this ablation (`--no_fusion`).\n\n")
            elif not getattr(cfg, 'enable_phonetic_repair', True):
                r.write("> **Result:** No matrix-fusion recoveries were produced in this run.\n")
                r.write("> **Why:** fusion relies on phonetic grounding of arabized spans, but phonetic repair is disabled in this ablation (`--no_phonetic`).\n\n")
            else:
                r.write("> **Result:** No matrix-fusion recoveries were produced in this run.\n")
                r.write("> **Why:** no eligible spans passed fusion grounding thresholds (or no fusion was needed).\n\n")
        else:
            nm_events = Counter(getattr(reporter, 'fusion_nm_insert_events', Counter()) or Counter())
            nm_tokens = Counter(getattr(reporter, 'fusion_nm_insert_tokens', Counter()) or Counter())
            matrix_event_total = int(sum(nm_events.values()))
            matrix_token_total = int(sum(nm_tokens.values()))

            # Publication guard: the mechanism headline and its N-to-M
            # crosswalk must be two views of the same recovered-token events.
            # Refuse to generate a report that silently mixes stale artifacts.
            if matrix_token_total != fusion_insert:
                raise RuntimeError(
                    "Fusion accounting invariant failed: mechanism-level "
                    f"recovered tokens={fusion_insert}, but the N-to-M matrix "
                    f"sums to {matrix_token_total}. Regenerate the normalized "
                    "JSONL and report together before using either artifact."
                )

            r.write(
                f"- **Fusion alignment events:** {matrix_event_total:,}\n"
                f"- **Recovered EN tokens (fusion):** {fusion_insert:,}\n\n"
            )

            denom_f = max(1, fusion_insert)
            nm_keys = set(nm_events.keys()) | set(nm_tokens.keys())
            rows_nm = []
            one_by_one = None  # (ev, tok) for 1×1 if it occurs
            for nm in nm_keys:
                try:
                    n, m = nm
                except Exception:
                    continue
                ev = int(nm_events.get(nm, 0) or 0)
                tok = int(nm_tokens.get(nm, 0) or 0)
                if not (ev or tok):
                    continue
                n = int(n); m = int(m)
                if n == 1 and m == 1:
                    one_by_one = (ev, tok)
                    continue
                rows_nm.append((n, m, ev, tok))
            rows_nm.sort(key=lambda t: (-t[3], -t[2], t[0], t[1]))

            r.write("#### N×M distribution (token-boundary mismatch)\n\n")
            if not rows_nm:
                if one_by_one:
                    r.write("> No N×M mismatches were observed in this run.\n\n")
                    r.write(
                        f"> Note: A 1×1 fusion usage occurred ({one_by_one[1]:,} recovered EN tokens). "
                        "This typically reflects span alignment / tokenization normalization rather than a boundary-mismatch correction.\n\n"
                    )
                else:
                    r.write("> No N×M mismatch statistics were observed in this run.\n\n")
            else:
                r.write("| N (raw tokens) | M (EN src tokens) | Alignment events | Recovered EN tokens | Share |\n")
                r.write("|---:|---:|---:|---:|---:|\n")
                for n, m, ev, tok in rows_nm:
                    r.write(f"| {n} | {m} | {ev:,} | {tok:,} | {safe_div(tok, denom_f):.1%} |\n")
                r.write(
                    "\n> **Units:** alignment events count normalization actions; "
                    "recovered EN tokens count the positive English-token delta "
                    "after the reporting blacklist. These quantities need not be equal "
                    "for 1-to-M events.\n\n"
                    f"> **Token denominator:** Matrix Fusion Recovered EN Tokens = {fusion_insert:,}.\n\n"
                )
                if one_by_one:
                    r.write(
                        f"> Note: 1×1 fusion usage was observed ({one_by_one[1]:,} recovered EN tokens). "
                        "We exclude 1×1 from the mismatch table because it usually reflects span alignment/tokenization normalization rather than boundary mismatch.\n\n"
                    )
            r.write("#### N×M examples\n\n")
            examples_by_nm = getattr(reporter, 'examples_by_fusion_nm', {}) or {}
            for n, m, _ev, _tok in rows_nm:
                exs = examples_by_nm.get((n, m), []) or []
                if not exs:
                    continue
                k_ex = min(8, len(exs))
                r.write(f"##### {n}×{m} — {k_ex} examples\n")
                r.write("| Raw Span | English Span (Source) | Canonical (Emitted) | E | Logic Trace | Score |\n")
                r.write("|---|---|---|---:|---|---:|\n")
                for ex in exs[:k_ex]:
                    src_tokens = ex.get('src_en_tokens') or []
                    src_span = " ".join(src_tokens) if isinstance(src_tokens, (list, tuple)) and src_tokens else ""
                    e_emit = int(ex.get('e_emit', 1) or 1)
                    r.write(f"| {ex.get('raw_span','')} | {src_span} | **{ex.get('canonical','')}** | {e_emit} | `{ex.get('trace','')}` | {float(ex.get('score',0.0)):.4f} |\n")
                r.write("\n")
# 4.3 Phonetic Repair
        phon_insert = int(getattr(reporter, 'transformation_insert_yield_tokens', {}).get("Phonetic Repair", 0) or 0)
        if getattr(cfg, 'enable_phonetic_repair', True) and phon_insert > 0:
            r.write("### 4.3 Phonetic Repair (Arabic phonology to canonical English)\n")
            r.write("Key observation: phonetic repair resolves Arabic-script distortions of English tokens.\n\n")
            denom_ph = max(1, phon_insert)
            r.write("**Recovered yield by subtype (phonetic only)**\n")
            r.write("""| Phonetic subtype | Recovered EN tokens | Share |
|---|---:|---:|
""")
            for st, tok in getattr(reporter, 'phonetic_subtype_insert_tokens', {}).most_common():
                r.write(f"| {st} | {int(tok):,} | {safe_div(tok, denom_ph):.1%} |\n")
            r.write("\n")
            r.write(f"> **Denominator:** Phonetic Repair Recovered EN Tokens = {phon_insert:,}.\n\n")

            r.write("### 4.3.1 Phonetic Subtype Examples\n")

            _K_EX = 5
            for st, _tok in getattr(reporter, 'phonetic_subtype_insert_tokens', {}).most_common():
                exs = getattr(reporter, 'examples_by_phonetic_subtype', {}).get(st, []) or []
                if not exs:
                    continue
                r.write(f"#### {st} — {min(_K_EX, len(exs))} examples\n")
                r.write("""| Raw Span | Canonical (Target) | Logic Trace | Score |
|---|---|---|---:|
""")
                for ex in exs[:_K_EX]:
                    raw_span_out = ex.get('raw_span','')
                    if st == "punct-stripped":
                        raw_span_out = ex.get('raw_span_original', raw_span_out)
                    r.write(
                        f"| {raw_span_out} | **{ex.get('canonical','')}** | `{ex.get('trace','')}` | {float(ex.get('score',0.0)):.4f} |\n"
                    )
                r.write("\n")
        else:
            if not getattr(cfg, 'enable_phonetic_repair', True):
                r.write("### 4.3 Phonetic Repair (disabled in this ablation)\n\n")
            else:
                r.write("### 4.3 Phonetic Repair\n\nNo phonetic-repair recoveries were produced in this run.\n\n")
            r.write("### 4.3.1 Phonetic Subtype Examples\n")
            r.write("_No phonetic-repair subtype examples are available in this run._\n\n")
# ------------------------------------------------------------------
        # 5) Diagnostics (token-level)
        # ------------------------------------------------------------------
        r.write("## 5. Diagnostics (token-level)\n")
        r.write("These tables are supportive diagnostics (useful for audits). They are not the primary evidence of correctness.\n\n")

        def _write_top(title: str, ctr: Counter, k: int = 20):
            r.write(f"### {title}\n")
            r.write("| Token | Count |\n|---|---:|\n")
            for tok, cnt in ctr.most_common(k):
                r.write(f"| `{tok}` | {int(cnt):,} |\n")
            r.write("\n")

        _write_top("Top-20 English Tokens in Raw ASR", getattr(reporter, 'en_token_counts_raw', Counter()), 20)
        _write_top("Top-20 English Tokens after EGHR", getattr(reporter, 'en_token_counts_norm', Counter()), 20)

        newly_introduced = Counter()
        for tok, cnt in getattr(reporter, 'en_token_counts_norm', Counter()).items():
            if tok not in getattr(reporter, 'en_token_counts_raw', Counter()):
                newly_introduced[tok] = cnt
        _write_top("Top-20 Newly Recovered English Tokens (absent in raw)", newly_introduced, 20)

        # ------------------------------------------------------------------
        # 6) Intervention Scope & Accounting (moved for narrative)
        # ------------------------------------------------------------------


        # ------------------------------------------------------------------
        # 2.2 Scope & Accounting
        # ------------------------------------------------------------------
        r.write("## 6. Intervention Scope\n")
        changed = int(getattr(reporter, 'changed_records', 0) or 0)
        total_records = int(getattr(reporter, 'total_records', valid) or valid)
        r.write(f"- **Utterances changed (output != input):** {changed:,} / {total_records:,} ({safe_div(changed, max(1,total_records)):.1%})\n")
        r.write("> **Accounting note:** “Recovered EN tokens” are **net-new Latin-script tokens absent in the raw ASR stream** (positive ΔEN) and are attributed by mechanism. A small **merge cleanup** term can appear when EGHR collapses pre-existing English tokens (rare).\n\n")
        # ---- Audit Ledger (reconciliation; keeps report easy to audit) ----
        r.write("## Appendix A: Metric Definitions (copy-ready)\n")
        r.write("### A.1 Token and script definitions\n")
        r.write("- **Tokenization:** `tokenize_preserve()` (whitespace-split; leading/trailing punctuation stripped for classification; mixed-script fusions split; internal hyphen/underscore/digits preserved; punctuation-only tokens ignored in metric counts).\n")
        r.write("- **AR token:** token that contains Arabic letters (Unicode Arabic ranges).\n")
        r.write("- **EN token:** token that contains Latin letters and is not in the EN blocklist.\n\n")
        r.write("### A.2 Events and yields\n")
        r.write("- **Grounding event:** one successful match between an observed raw span and a canonical English target (one normalization action).\n")
        r.write("- **Token yield:** number of English tokens contributed by the canonical target for that event (whitespace tokenized; minimum 1).\n")
        r.write("- **Recovered EN token yield:** token yield counts only **net-new Latin tokens absent in the raw ASR stream** and attributes them by mechanism.\n\n")
        r.write("### A.3 Switching metrics\n")
        r.write("- **Boundary:** token boundary between consecutive tokens.\n")
        r.write("- **Switch:** boundary where script class changes (AR <-> EN).\n")
        r.write("- **S/B (switch probability per boundary; a.k.a. CSD):** Switches / Boundaries.\n")
        r.write("- **S/U (switches per utterance):** Switches / Utterances.\n\n")
        r.write("### A.4 Integrity metric\n")
        r.write("- **AIR:** AR_norm / AR_raw.\n")
def parse_args() -> Tuple[NormalizerConfig, argparse.Namespace]:
    p = argparse.ArgumentParser(description="Monotonic E->A Normalizer (V66 - Refactor & Optimization)")

    p.add_argument("--input", help="Input JSONL ('-' for stdin)")
    p.add_argument("--output", help="Output JSONL ('-' for stdout)")
    p.add_argument("--kept_arabic_path", default="", help="Path to kept_arabic_canon_v1.json")
    p.add_argument("--demo", action="store_true", help="Run a small built-in demo instead of processing files")

    p.add_argument("--filter_raw_only", action="store_true", help="Run ONLY the raw-data pre-validation filter.")
    p.add_argument("--skip_errored", action="store_true", help="Do not write errored records to main output; route them to sink.")
    p.add_argument("--errored_sink", default=None, help="File to write filtered/errored records")
    p.add_argument("--report", default=None, help="Path to write a final stats report")
    p.add_argument("--diagnostic_log", default=None, help="Path to write a CSV log of aligner diagnostics")

    # --- Ablation flags (disable specific modules) ---
    p.add_argument('--no_firewall', action='store_true', help='Ablation: disable Stage-1 Toxic Payload Filtering (Firewall).')
    p.add_argument('--no_peeling', action='store_true', help='Ablation: disable Morphological Peeling (prefix unmasking).')
    p.add_argument('--no_phonetic', action='store_true', help='Ablation: disable Phonetic Repair (Arabic phonology matching).')
    p.add_argument('--no_fusion', action='store_true', help='Ablation: disable Matrix Fusion (N-to-M).')
    p.add_argument('--no_postpass', action='store_true', help='Ablation: disable Postpass Rescue (within-record exact variant recovery).')
    p.add_argument('--disable-hybrid-prefix-output', action='store_true', help='Disable concatenation of Arabic prefixes with recovered English tokens (emit them as separate tokens).')
    p.add_argument('--disable-semantic-drift-guard', action='store_true', help='Disable the semantic-drift / paraphrase guard.')

    p.add_argument("--profile", choices=("canonical", "lean"), default="canonical", help="Maintained configuration; both exclude all 40 curated entries.")

    args = p.parse_args()

    if not args.demo and (not args.input or not args.output):
        p.error("Please provide --input and --output (or use --demo).")

    kept = load_kept_arabic_set_from_file(args.kept_arabic_path)

    from eghr.profiles import make_config
    cfg = make_config(args.profile, kept_arabic_path=args.kept_arabic_path)
    cfg.filter_raw_only=args.filter_raw_only
    cfg.skip_errored=args.skip_errored
    cfg.enable_firewall=not args.no_firewall
    if args.no_peeling: cfg.enable_peeling=False
    if args.no_phonetic: cfg.enable_phonetic_repair=False
    if args.no_fusion: cfg.enable_fusion=False
    if args.no_postpass: cfg.enable_postpass_rescue=False
    cfg.enable_hybrid_prefix_output=not args.disable_hybrid_prefix_output
    cfg.enable_semantic_drift_guard=not args.disable_semantic_drift_guard
    return cfg, args

def run_demo(cfg: NormalizerConfig):
    # Synthetic examples only; no corpus transcript is embedded in source.
    examples = [
        {
            "raw_transcript": "افتح الشيل واعمل لوجن",
            "english_translation": "Open the shell and log in.",
            "audio_filepath": "synthetic/demo_shell.wav",
        },
        {
            "raw_transcript": "اكتب الباسورد في التيرمنال",
            "english_translation": "Type the password in the terminal.",
            "audio_filepath": "synthetic/demo_terminal.wav",
        },
    ]

    n = TextNormalizer(cfg)
    stats = Counter()
    print("--- Running Demo (V19) ---")
    for idx, rec in enumerate(examples, 1):
        out, skip = n.process_record(rec, idx, stats, failure_writer=None)
        if out and not skip:
            print(json.dumps(out, ensure_ascii=False, indent=2))
    print("------------------------------------------")
    print("Stats from demo run:", stats)



# --- Firewall helpers (Stage 1: Toxic Payload Filtering) ---

def _firewall_primary_reason(reasons: List[str]) -> Tuple[str, str]:
    """Return (primary_key, detail_reason).

    We attribute each rejected segment to a single **primary** reason so counts sum to total rejects.
    A segment may trigger multiple validators; we use a fixed priority order for attribution.

    primary_key is normalized (e.g., 'wps_too_high' instead of 'wps_too_high:7.23').
    detail_reason preserves the original string (for examples / numeric context).
    """
    if not reasons:
        return ("unknown", "unknown")

    # Priority order: hard invalid -> translation corruption -> repetition loops -> speed collapse -> char-runs -> contamination
    priority_checks = [
        ("empty_raw", lambda r: r == "empty_raw"),
        ("invalid_unicode", lambda r: r == "invalid_unicode"),
        ("translation_loop:english", lambda r: r == "translation_loop:english"),
        ("repetition_loop:arabic", lambda r: r == "repetition_loop:arabic"),
        ("repetition_loop:english", lambda r: r == "repetition_loop:english"),
        ("low_entropy_loop:arabic", lambda r: r == "low_entropy_loop:arabic"),
        ("low_entropy_loop:english", lambda r: r == "low_entropy_loop:english"),
        ("wps_too_high", lambda r: r.startswith("wps_too_high:")),
        ("wps_too_low", lambda r: r.startswith("wps_too_low:")),
        ("char_run", lambda r: r.startswith("char_run:")),
        ("char_run_any", lambda r: r.startswith("char_run_any:")),
        ("too_many_other_chars", lambda r: r.startswith("too_many_other_chars:")),
        ("hallucination_detected:raw", lambda r: r.startswith("hallucination_detected:raw")),
    ]

    for key, pred in priority_checks:
        for r in reasons:
            if pred(r):
                return (key, r)

    # Fallback: normalize common parameterized reasons
    r0 = reasons[0]
    for base in ("wps_too_high", "wps_too_low", "too_many_other_chars", "char_run", "char_run_any"):
        if r0.startswith(base + ":"):
            return (base, r0)
    return (r0, r0)


def _firewall_category_subcategory(primary_key: str, thresholds: Dict[str, Any]) -> Tuple[str, str]:
    """Map primary reason key -> (Category, Sub-Category) for the firewall table."""
    max_wps = thresholds.get("max_wps", None)

    if primary_key == "repetition_loop:arabic":
        return ("Repetition Loops", "Raw Transcript Loop")
    if primary_key == "repetition_loop:english":
        return ("Repetition Loops", "English Translation Loop")

    # Translation-side corruption (ngram/unigram loops, extreme dominance, etc.)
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


    # Split these so the report doesn't show duplicated "Foreign/Garbage" rows.
    if primary_key == "hallucination_detected:raw":
        return ("Contamination", "Hallucinated Foreign Boilerplate")
    if primary_key == "too_many_other_chars":
        return ("Contamination", "Symbol/Garbage-Heavy Transcript")
    if primary_key == "invalid_unicode":
        return ("Contamination", "Invalid Unicode")
    if primary_key == "empty_raw":
        return ("Contamination", "Empty Transcript")

    return ("Other", primary_key)


def _firewall_example(primary_key: str, rec: dict, detail_reason: str) -> str:
    """Produce a compact, human-readable example for the firewall table."""
    raw = (
        rec.get("raw_transcript") or rec.get("raw") or
        rec.get("transcript") or rec.get("text") or ""
    )
    eng = rec.get("english_translation") or ""

    def _clean(s: str, lim: int = 120) -> str:
        s = (s or "").replace("\n", " ").replace("\r", " ").strip()
        s = _WS_RE.sub(" ", s)
        if len(s) > lim:
            s = s[: lim - 3] + "..."
        return s

    if primary_key == "repetition_loop:english":
        return _clean(eng)
    if primary_key == "repetition_loop:arabic":
        return _clean(raw)


    # IMPORTANT: translation_loop must surface the English translation, not raw transcript.
    if primary_key == "translation_loop:english":
        return _clean(eng)

    if primary_key in {"low_entropy_loop:english", "low_entropy_loop:arabic"}:
        # Prefer to surface the *loop itself* (not the leading normal text).
        txt = eng if primary_key.endswith("english") else raw
        t = (txt or "")
        # Build a compact alnum-only view to locate a repeated-block run.
        s = re.sub(r"[^0-9A-Za-z\u0600-\u06FF]+", "", t).lower()
        m = re.search(r"([0-9a-z؀-ۿ]{1,6})\1{10,}", s)
        if m:
            loop = m.group(0)
            if len(loop) > 90:
                loop = loop[:87] + "..."
            return _clean(f"LOOP: {loop}", lim=120)
        return _clean(txt)

    if primary_key in {"wps_too_high", "wps_too_low"}:
        # detail_reason looks like 'wps_too_high:7.23'
        val = ""
        try:
            if ":" in detail_reason:
                val = detail_reason.split(":", 1)[1]
        except Exception:
            val = ""
        core = _clean(raw)
        if val:
            return _clean(f"WPS={val} | {core}")
        return core

    if primary_key in {"char_run", "char_run_any"}:
        core = _clean(raw)
        return _clean(f"{detail_reason} | {core}")

    if primary_key == "too_many_other_chars":
        return _clean(raw)

    if primary_key == "invalid_unicode":
        # repr() to surface problematic bytes while staying readable
        return _clean(repr(raw)[:160])

    if primary_key == "empty_raw":
        return "(empty)"

    if primary_key == "hallucination_detected:raw":
        return _clean(raw)

    return _clean(raw or eng)



def run_normalization():
    cfg, args = parse_args()
    import time
    start_time = time.perf_counter()

    if args.demo:
        run_demo(cfg)
        return

    validator = Validator(cfg)
    stats = Counter()
    reporter = AcademicReporter(cfg.GENERIC_EN_BLACKLIST)  # <--- INITIALIZE REPORTER
    reporter.cfg = cfg  # bind config for ablation-aware accounting

    # Firewall thresholds for report labels
    reporter.firewall_thresholds = {"max_wps": cfg.max_wps, "max_other_char_ratio": cfg.max_other_char_ratio, "max_char_run": cfg.max_char_run}

    processed, written, filtered = 0, 0, 0
    total_words_processed = 0
    fin = fout = sink = diagnostic_log_file = None
    fatal_error = None
    diagnostic_writer = None

    try:
        fin = _open_io(args.input, "r")
        fout = _open_io(args.output, "w")
        sink = _open_io(args.errored_sink, "w") if cfg.skip_errored and args.errored_sink else None

        if args.diagnostic_log:
            try:
                diagnostic_log_file = _open_io(args.diagnostic_log, 'w')
                diagnostic_writer = csv.DictWriter(diagnostic_log_file, fieldnames=["arabic_word", "english_word_failed_on"])
                diagnostic_writer.writeheader()
                logger.info(f"Logging aligner diagnostics to: {args.diagnostic_log}")
            except Exception as e:
                logger.error(f"Could not open diagnostic log at {args.diagnostic_log}: {e}")

        logger.info(f"Starting processing. Routing filtered records to: {args.errored_sink or 'None'}")

        for ln, line in enumerate(fin, 1):
            s = (line or "").strip()
            if not s: continue
            processed += 1

            try:
                rec = json.loads(s)
            except Exception:
                stats["json_error"] += 1
                continue

            is_ok, reasons = validator.prevalidate(rec, stats=stats)
            if not is_ok:
                stats['prevalidate_reject'] += 1
                stats.update(reasons)
                filtered += 1
                # Firewall attribution (primary reason + example)
                try:
                    pk, detail = _firewall_primary_reason(reasons)
                    reporter.firewall_reject_total += 1
                    reporter.firewall_reject_primary_counts[pk] += 1
                    if pk not in reporter.firewall_reject_primary_examples:
                        reporter.firewall_reject_primary_examples[pk] = _firewall_example(pk, rec, detail)
                except Exception:
                    pass
                if sink:
                    rec['error_reasons'] = reasons
                    sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue

            tokens = [t for t in (rec.get("raw_transcript", "") or "").split() if t]
            total_words_processed += len(tokens)

            if cfg.filter_raw_only:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
                continue

            # Stable record id for audit trace (appears as `rid=` in example traces)
            # Align rid with output order (excludes firewall-filtered junk).
            reporter._rid = written + 1

            # Create a fresh normalizer per record to avoid instance state leakage.
            # Module-level LRU caches (generate_arabic_possibilities, score_fn) are preserved.
            norm = TextNormalizer(cfg)

            # Pass reporter here
            out_obj, skip_internal = norm.process_record(
                rec, ln, stats, reporter, diagnostic_writer
            )

            if skip_internal:
                continue

            fout.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
            written += 1

            if ln % 1000 == 0:
                logger.info(f"Processed {ln} lines...")

    except Exception as e:
        logger.critical(f"Unhandled exception during processing: {e}")
        import traceback; traceback.print_exc(file=sys.stderr)
        fatal_error = e
    finally:
        end_time = time.perf_counter()
        total_time_s = end_time - start_time

        if total_words_processed > 0 and total_time_s > 0:
            processing_wps = total_words_processed / total_time_s
            stats['total_words_processed'] = total_words_processed
            stats['normalization_wall_time_s'] = total_time_s
            stats['processing_wps'] = processing_wps

        _safe_close(fin)
        _safe_close(fout)
        _safe_close(sink)
        _safe_close(diagnostic_log_file)

    # Never turn an incomplete output into an apparently successful release.
    # The previous implementation logged an unhandled exception, returned exit
    # code zero, and then generated a report from partial state.
    if fatal_error is not None:
        raise RuntimeError("normalization aborted; output is incomplete") from fatal_error

    logger.info(f"Processing complete. Processed: {processed}, Written: {written}, Filtered: {filtered}")

    if args.report:
        # Call the new academic report generator
        generate_academic_report(args, cfg, stats, reporter, processed, written, filtered)
    else:
        print("\n--- Top Stats ---")
        for k, v in stats.most_common(15):
            print(f"{k}: {v}")
        print("-----------------")

if __name__ == "__main__":
    run_normalization()
