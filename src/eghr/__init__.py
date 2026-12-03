"""Evidence-Grounded Hybrid Recovery (EGHR).

Recover English words that an Arabic-dominant ASR system wrote in Arabic script, using
the same recognizer's English translation as the source of candidates.
"""

__all__ = ["__version__", "recover", "Recoverer", "Result", "VARIANTS"]
__version__ = "1.0.0"


def __getattr__(name):  # lazy import keeps `import eghr` light
    if name in ("recover", "Recoverer", "Result", "VARIANTS"):
        from eghr import api

        return getattr(api, name)
    raise AttributeError(name)
