"""Configuration-facing exports for the EGHR normalizer."""

from __future__ import annotations

from typing import Any, Callable

# Lazy imports to break circular dependency:
# normalization_monolith -> core.text_utils -> core.__init__ -> core.config -> normalization_monolith
_NormalizerConfig: Any = None
_load_kept_arabic_set_from_file: Callable | None = None
_parse_args: Callable | None = None


def _load_config_funcs() -> None:
    global _NormalizerConfig, _load_kept_arabic_set_from_file, _parse_args
    if _NormalizerConfig is None:
        from eghr.legacy.normalization_monolith import (
            NormalizerConfig as _NC,
            load_kept_arabic_set_from_file as _lkas,
            parse_args as _pa,
        )
        _NormalizerConfig = _NC
        _load_kept_arabic_set_from_file = _lkas
        _parse_args = _pa


def NormalizerConfig(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
    _load_config_funcs()
    return _NormalizerConfig(*args, **kwargs)  # type: ignore[misc]


def load_kept_arabic_set_from_file(*args: Any, **kwargs: Any) -> Any:
    _load_config_funcs()
    return _load_kept_arabic_set_from_file(*args, **kwargs)  # type: ignore[misc]


def parse_args(*args: Any, **kwargs: Any) -> Any:
    _load_config_funcs()
    return _parse_args(*args, **kwargs)  # type: ignore[misc]


__all__ = [
    "NormalizerConfig",
    "load_kept_arabic_set_from_file",
    "parse_args",
]
