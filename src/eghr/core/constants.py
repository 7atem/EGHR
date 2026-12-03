"""Named constants for the EGHR normalizer.

These values were previously hardcoded throughout the legacy monolith.
Centralizing them supports reproducible ablation studies and future calibration.
"""

from __future__ import annotations

# =============================================================================
# Alignment thresholds
# =============================================================================
MIN_ACCEPT_SINGLE_DEFAULT: float = 0.80
MIN_ACCEPT_SPAN_DEFAULT: float = 0.78
MAX_ALIGN_WINDOW_DEFAULT: int = 25
MAX_SPAN_LENGTH_DEFAULT: int = 3

# =============================================================================
# Anchor search penalties & margins
# =============================================================================
DIST_PENALTY_DEFAULT: float = 0.008
FUSION_PENALTY_DEFAULT: float = 0.01
MATCH_MARGIN_DEFAULT: float = 0.06
HIGH_CONF_DEFAULT: float = 0.95

# =============================================================================
# Beam peel search
# =============================================================================
BEAM_WIDTH_DEFAULT: int = 5
BEAM_MAX_DEPTH_DEFAULT: int = 3
PREFIX_PEEL_MIN_DEFAULT: float = 0.80

# =============================================================================
# Score function gates
# =============================================================================
SCORE_LENGTH_RATIO_FLOOR: float = 0.40
SCORE_JACCARD_FLOOR: float = 0.40
SCORE_COVERAGE_MIN_LONG: float = 0.75
SCORE_COVERAGE_MIN_SHORT: float = 0.67
SCORE_BIGRAM_JACCARD_MIN_LONG: float = 0.10
SCORE_BIGRAM_JACCARD_MIN_SHORT: float = 0.30
SCORE_JW_RAW_MIN_LONG: float = 0.30
SCORE_JW_RAW_MIN_SHORT: float = 0.45
SCORE_SHORT_CONS_JW_RAW_MIN: float = 0.90
SCORE_NOISE_RATIO_HARD_KILL: float = 0.60
SCORE_NOISE_RATIO_PENALTY: float = 0.35
SCORE_MISSING_RATIO_PENALTY: float = 0.40

# =============================================================================
# Validator / firewall
# =============================================================================
MAX_OTHER_CHAR_RATIO_DEFAULT: float = 0.35
MAX_CHAR_RUN_DEFAULT: int = 15
MAX_WPS_DEFAULT: float = 6.0
MIN_WPS_LOW: float = 0.05
TRANSLATION_MAX_CHARS_DEFAULT: int = 800
TRANSLATION_MIN_WORDS_FOR_CHECKS: int = 40
TRANSLATION_UNIQUE_WORD_RATIO_FLOOR: float = 0.15
TRANSLATION_TOKEN_DOMINANCE_RATIO: float = 0.25
TRANSLATION_NGRAM_REPEAT_FLOOR: int = 30

# Repetition loop detection
REPETITION_UNIQUE_RATIO_THRESHOLD: float = 0.20
REPETITION_DOMINANCE_RATIO_THRESHOLD: float = 0.45

# Low-entropy loop detection
LOW_ENTROPY_MIN_LENGTH: int = 120
LOW_ENTROPY_MAX_UNIQUE_CHARS_HARD: int = 3
LOW_ENTROPY_BLOCK_REPEAT_THRESHOLD_SHORT: int = 18
LOW_ENTROPY_BLOCK_REPEAT_THRESHOLD_LONG: int = 25

# =============================================================================
# Long-distance rescue
# =============================================================================
LONG_DISTANCE_RESCUE_AR_CAP_DEFAULT: int = 60
LONG_DISTANCE_RESCUE_EN_LOOKAHEAD_DEFAULT: int = 220

# =============================================================================
# Cache sizes
# =============================================================================
CANON_AR_CACHE_SIZE: int = 131072
TOKENIZE_CORES_CACHE_SIZE: int = 131072
SCORE_FN_CACHE_SIZE: int = 65536
BIGRAMS_CACHE_SIZE: int = 65536

# =============================================================================
# Fusion
# =============================================================================
FUSION_TRY_BELOW_DEFAULT: float = 0.96
FUSION_SYNERGY_MARGIN_DEFAULT: float = 0.02
FUSION_MIN_COMPONENT_EVIDENCE: float = 0.55
FUSION_HARD_REJECT_COMPONENT_EVIDENCE: float = 0.10
FUSION_COLLAPSED_OK_MIN_SCORE: float = 0.95
FUSION_FORCE_FUSE_MIN_SCORE: float = 0.90

# =============================================================================
# Gap salvage
# =============================================================================
GAP_SALVAGE_SINGLE_MIN_SCORE: float = 0.88
GAP_SALVAGE_SINGLE_BREAK_SCORE: float = 0.97
GAP_SALVAGE_FUSION_MIN_SCORE: float = 0.90
GAP_SALVAGE_FUSION_BREAK_SCORE: float = 0.97

# =============================================================================
# Reporting
# =============================================================================
MATCH_LOG_MAX: int = 200_000

__all__ = [
    "MIN_ACCEPT_SINGLE_DEFAULT",
    "MIN_ACCEPT_SPAN_DEFAULT",
    "MAX_ALIGN_WINDOW_DEFAULT",
    "MAX_SPAN_LENGTH_DEFAULT",
    "DIST_PENALTY_DEFAULT",
    "FUSION_PENALTY_DEFAULT",
    "MATCH_MARGIN_DEFAULT",
    "HIGH_CONF_DEFAULT",
    "BEAM_WIDTH_DEFAULT",
    "BEAM_MAX_DEPTH_DEFAULT",
    "PREFIX_PEEL_MIN_DEFAULT",
    "SCORE_LENGTH_RATIO_FLOOR",
    "SCORE_JACCARD_FLOOR",
    "SCORE_COVERAGE_MIN_LONG",
    "SCORE_COVERAGE_MIN_SHORT",
    "SCORE_BIGRAM_JACCARD_MIN_LONG",
    "SCORE_BIGRAM_JACCARD_MIN_SHORT",
    "SCORE_JW_RAW_MIN_LONG",
    "SCORE_JW_RAW_MIN_SHORT",
    "SCORE_SHORT_CONS_JW_RAW_MIN",
    "SCORE_NOISE_RATIO_HARD_KILL",
    "SCORE_NOISE_RATIO_PENALTY",
    "SCORE_MISSING_RATIO_PENALTY",
    "MAX_OTHER_CHAR_RATIO_DEFAULT",
    "MAX_CHAR_RUN_DEFAULT",
    "MAX_WPS_DEFAULT",
    "MIN_WPS_LOW",
    "TRANSLATION_MAX_CHARS_DEFAULT",
    "TRANSLATION_MIN_WORDS_FOR_CHECKS",
    "TRANSLATION_UNIQUE_WORD_RATIO_FLOOR",
    "TRANSLATION_TOKEN_DOMINANCE_RATIO",
    "TRANSLATION_NGRAM_REPEAT_FLOOR",
    "REPETITION_UNIQUE_RATIO_THRESHOLD",
    "REPETITION_DOMINANCE_RATIO_THRESHOLD",
    "LOW_ENTROPY_MIN_LENGTH",
    "LOW_ENTROPY_MAX_UNIQUE_CHARS_HARD",
    "LOW_ENTROPY_BLOCK_REPEAT_THRESHOLD_SHORT",
    "LOW_ENTROPY_BLOCK_REPEAT_THRESHOLD_LONG",
    "LONG_DISTANCE_RESCUE_AR_CAP_DEFAULT",
    "LONG_DISTANCE_RESCUE_EN_LOOKAHEAD_DEFAULT",
    "CANON_AR_CACHE_SIZE",
    "TOKENIZE_CORES_CACHE_SIZE",
    "SCORE_FN_CACHE_SIZE",
    "BIGRAMS_CACHE_SIZE",
    "FUSION_TRY_BELOW_DEFAULT",
    "FUSION_SYNERGY_MARGIN_DEFAULT",
    "FUSION_MIN_COMPONENT_EVIDENCE",
    "FUSION_HARD_REJECT_COMPONENT_EVIDENCE",
    "FUSION_COLLAPSED_OK_MIN_SCORE",
    "FUSION_FORCE_FUSE_MIN_SCORE",
    "GAP_SALVAGE_SINGLE_MIN_SCORE",
    "GAP_SALVAGE_SINGLE_BREAK_SCORE",
    "GAP_SALVAGE_FUSION_MIN_SCORE",
    "GAP_SALVAGE_FUSION_BREAK_SCORE",
    "MATCH_LOG_MAX",
]
