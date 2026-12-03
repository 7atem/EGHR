"""Morphological peeling and boundary normalization.

This module is a staging area for the extraction of morphology logic
from the legacy monolith.  Currently it re-exports the stable symbols so
that the public API can migrate without breaking the verified result path.
"""

from __future__ import annotations

from typing import Any, Callable

# Lazy imports to break circular dependency:
# normalization_monolith -> core.firewall -> core.__init__ -> core.morphology -> morphology_engine -> normalization_monolith
_build_boundary_unit_impl: Callable | None = None
_is_kept_arabic_impl: Callable | None = None
_normalize_boundary_layers_impl: Callable | None = None
_peel_prefix_impl: Callable | None = None
_peel_suffix_clitic_impl: Callable | None = None
_peel_suffix_plural_impl: Callable | None = None


def _load_morphology_funcs() -> None:
    global _build_boundary_unit_impl, _is_kept_arabic_impl
    global _normalize_boundary_layers_impl, _peel_prefix_impl
    global _peel_suffix_clitic_impl, _peel_suffix_plural_impl
    if _build_boundary_unit_impl is None:
        from eghr.legacy.normalization_monolith import (
            _build_boundary_unit as _bbu,
            is_kept_arabic as _ika,
            normalize_boundary_layers as _nbl,
            peel_prefix as _pp,
            peel_suffix_clitic as _psc,
            peel_suffix_plural as _psp,
        )
        _build_boundary_unit_impl = _bbu
        _is_kept_arabic_impl = _ika
        _normalize_boundary_layers_impl = _nbl
        _peel_prefix_impl = _pp
        _peel_suffix_clitic_impl = _psc
        _peel_suffix_plural_impl = _psp


def _build_boundary_unit(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
    _load_morphology_funcs()
    assert _build_boundary_unit_impl is not None
    return _build_boundary_unit_impl(*args, **kwargs)


def is_kept_arabic(*args: Any, **kwargs: Any) -> Any:
    _load_morphology_funcs()
    assert _is_kept_arabic_impl is not None
    return _is_kept_arabic_impl(*args, **kwargs)


def normalize_boundary_layers(*args: Any, **kwargs: Any) -> Any:
    _load_morphology_funcs()
    assert _normalize_boundary_layers_impl is not None
    return _normalize_boundary_layers_impl(*args, **kwargs)


def peel_prefix(*args: Any, **kwargs: Any) -> Any:
    _load_morphology_funcs()
    assert _peel_prefix_impl is not None
    return _peel_prefix_impl(*args, **kwargs)


def peel_suffix_clitic(*args: Any, **kwargs: Any) -> Any:
    _load_morphology_funcs()
    assert _peel_suffix_clitic_impl is not None
    return _peel_suffix_clitic_impl(*args, **kwargs)


def peel_suffix_plural(*args: Any, **kwargs: Any) -> Any:
    _load_morphology_funcs()
    assert _peel_suffix_plural_impl is not None
    return _peel_suffix_plural_impl(*args, **kwargs)


__all__ = [
    "_build_boundary_unit",
    "is_kept_arabic",
    "normalize_boundary_layers",
    "peel_prefix",
    "peel_suffix_clitic",
    "peel_suffix_plural",
]
