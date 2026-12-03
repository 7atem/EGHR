"""Public facade for the EGHR normalization engine.

This module keeps the stable import path for the normalization engine while the
large inherited implementation lives under ``eghr.legacy``.
"""

from __future__ import annotations

from typing import Any, Callable

# Lazy import to break circular dependency:
# normalization_monolith -> core.text_utils -> core.__init__ -> core.normalization -> normalization_monolith
_run_normalization: Callable | None = None


def run_normalization(*args: Any, **kwargs: Any) -> Any:
    global _run_normalization
    if _run_normalization is None:
        from eghr.legacy.normalization_monolith import run_normalization as _rn
        _run_normalization = _rn
    return _run_normalization(*args, **kwargs)


__all__ = ["run_normalization"]
