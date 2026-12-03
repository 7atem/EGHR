"""Runtime-facing exports for demos and normalization execution."""

from __future__ import annotations

from eghr.legacy.normalization_monolith import TextNormalizer, run_demo, run_normalization

__all__ = [
    "TextNormalizer",
    "run_demo",
    "run_normalization",
]
