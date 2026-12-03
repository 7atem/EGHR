"""Morphology and token-boundary helpers exported from the legacy normalizer."""

from __future__ import annotations

from eghr.core.morphology_engine import (
    is_kept_arabic,
    normalize_boundary_layers,
    peel_prefix,
    peel_suffix_clitic,
    peel_suffix_plural,
)
from eghr.core.phonetic_maps import generate_arabic_possibilities

__all__ = [
    "is_kept_arabic",
    "peel_prefix",
    "peel_suffix_plural",
    "peel_suffix_clitic",
    "normalize_boundary_layers",
    "generate_arabic_possibilities",
]
