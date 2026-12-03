"""Alignment and scoring helpers exported from the legacy normalizer."""

from __future__ import annotations

from typing import Any, Callable

from eghr.core.scoring import score_fn

# Lazy import to break circular dependency:
# eghr.core.alignment -> eghr.legacy.normalization_monolith -> eghr.core.firewall -> eghr.core.__init__ -> eghr.core.alignment
_beam_peel_search: Callable | None = None
_sequence_aligner: Callable | None = None


def _load_aligner_funcs() -> None:
    global _beam_peel_search, _sequence_aligner
    if _beam_peel_search is None or _sequence_aligner is None:
        from eghr.legacy.normalization_monolith import beam_peel_search, sequence_aligner
        _beam_peel_search = beam_peel_search
        _sequence_aligner = sequence_aligner


def beam_peel_search(*args: Any, **kwargs: Any) -> Any:
    _load_aligner_funcs()
    return _beam_peel_search(*args, **kwargs)  # type: ignore[misc]


def sequence_aligner(*args: Any, **kwargs: Any) -> Any:
    _load_aligner_funcs()
    return _sequence_aligner(*args, **kwargs)  # type: ignore[misc]


__all__ = [
    "score_fn",
    "beam_peel_search",
    "sequence_aligner",
]
