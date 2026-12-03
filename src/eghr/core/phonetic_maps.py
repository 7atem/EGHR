"""Phonetic expansion and Arabic possibility generation.

This module is a staging area for the extraction of phonetic mapping logic
from the legacy monolith.  Currently it re-exports the stable symbols so
that the public API can migrate without breaking the verified result path.
"""

from __future__ import annotations

from typing import Any, Callable

# Lazy imports to break circular dependency:
# normalization_monolith -> core.text_utils -> core.__init__ -> core.morphology -> phonetic_maps -> normalization_monolith
_expand_token_impl: Callable | None = None
_generate_arabic_possibilities_impl: Callable | None = None


def _load_phonetic_funcs() -> None:
    global _expand_token_impl, _generate_arabic_possibilities_impl
    if _expand_token_impl is None:
        from eghr.legacy.normalization_monolith import (
            _expand_token as _et,
            generate_arabic_possibilities as _gap,
        )
        _expand_token_impl = _et
        _generate_arabic_possibilities_impl = _gap


def _expand_token(*args: Any, **kwargs: Any) -> Any:
    _load_phonetic_funcs()
    return _expand_token_impl(*args, **kwargs)  # type: ignore[misc]


def generate_arabic_possibilities(*args: Any, **kwargs: Any) -> Any:
    _load_phonetic_funcs()
    return _generate_arabic_possibilities_impl(*args, **kwargs)  # type: ignore[misc]


__all__ = [
    "_expand_token",
    "generate_arabic_possibilities",
]
