"""Public core API for the modernized EGHR package.

All exports are loaded lazily via __getattr__ to prevent circular imports
between the legacy monolith and the modernized core submodules.
"""

from typing import Any

# Modules that do NOT create circular dependencies can be imported eagerly.
from eghr.core.config import NormalizerConfig, load_kept_arabic_set_from_file, parse_args
from eghr.core.firewall import firewall_category_subcategory, firewall_example, firewall_primary_reason
from eghr.core.scoring import score_fn
from eghr.core.text_utils import canon_ar, has_ar_letters, has_latin_letters, strip_diacritics
from eghr.core.tokenization import (
    calculate_metrics,
    detokenize,
    extract_en_tokens,
    split_mixed_script_core,
    strip_punct,
    tokenize_cores,
    tokenize_preserve,
)

# Lazy-load map: attribute name -> (module_path, symbol_name)
_LAZY_MAP: dict[str, tuple[str, str]] = {
    "beam_peel_search": ("eghr.core.alignment", "beam_peel_search"),
    "sequence_aligner": ("eghr.core.alignment", "sequence_aligner"),
    "generate_arabic_possibilities": ("eghr.core.morphology", "generate_arabic_possibilities"),
    "is_kept_arabic": ("eghr.core.morphology", "is_kept_arabic"),
    "normalize_boundary_layers": ("eghr.core.morphology", "normalize_boundary_layers"),
    "peel_prefix": ("eghr.core.morphology", "peel_prefix"),
    "peel_suffix_clitic": ("eghr.core.morphology", "peel_suffix_clitic"),
    "peel_suffix_plural": ("eghr.core.morphology", "peel_suffix_plural"),
    "run_normalization": ("eghr.core.normalization", "run_normalization"),
    "AcademicReporter": ("eghr.core.reporting", "AcademicReporter"),
    "generate_academic_report": ("eghr.core.reporting", "generate_academic_report"),
    "TextNormalizer": ("eghr.core.runtime", "TextNormalizer"),
    "run_demo": ("eghr.core.runtime", "run_demo"),
    "Validator": ("eghr.core.validation", "Validator"),
    "_firewall_category_subcategory": ("eghr.core.validation", "_firewall_category_subcategory"),
    "_firewall_example": ("eghr.core.validation", "_firewall_example"),
    "_firewall_primary_reason": ("eghr.core.validation", "_firewall_primary_reason"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        module_path, symbol_name = _LAZY_MAP[name]
        module = __import__(module_path, fromlist=[symbol_name])
        return getattr(module, symbol_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "NormalizerConfig",
    "load_kept_arabic_set_from_file",
    "parse_args",
    "firewall_primary_reason",
    "firewall_category_subcategory",
    "firewall_example",
    "Validator",
    "_firewall_primary_reason",
    "_firewall_category_subcategory",
    "_firewall_example",
    "strip_diacritics",
    "canon_ar",
    "has_ar_letters",
    "has_latin_letters",
    "split_mixed_script_core",
    "tokenize_cores",
    "tokenize_preserve",
    "detokenize",
    "strip_punct",
    "calculate_metrics",
    "extract_en_tokens",
    "is_kept_arabic",
    "peel_prefix",
    "peel_suffix_plural",
    "peel_suffix_clitic",
    "normalize_boundary_layers",
    "generate_arabic_possibilities",
    "score_fn",
    "beam_peel_search",
    "sequence_aligner",
    "AcademicReporter",
    "generate_academic_report",
    "TextNormalizer",
    "run_demo",
    "run_normalization",
]
