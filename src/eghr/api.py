"""Public interface to the three frozen EGHR variants.

EGHR edits a raw Arabic-script ASR transcript using the same recognizer's English
translation: the translation *proposes* English words, and a phonetically consistent
span of the transcript *authorizes* each edit.

    >>> from eghr import recover
    >>> r = recover("ونوع معين من الابليكيشن",
    ...             "one operating system and a specific type of application",
    ...             variant="lean")
    >>> r.text
    'ونوع معين من الapplication'

The engines are the frozen files used for the published results
(``eghr/legacy/normalization_monolith.py`` for Lean and Full, ``eghr/safe/eghr_v6.py``
for Safe). This module only loads them with the published configurations; it does not
change their behaviour.
"""
from __future__ import annotations

import sys
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

__all__ = ["VARIANTS", "Result", "Recoverer", "recover"]

VARIANTS = ("safe", "full", "lean")
CAMELBERT_REPO = "CAMeL-Lab/bert-base-arabic-camelbert-da"
CAMELBERT_REVISION = "231698eab9ebf0ae7b518a64277b81b2fe829f2d"  # snapshot used for the paper

_PKG = Path(__file__).resolve().parent
_RES = _PKG / "resources"
_SAFE_DIR = _PKG / "safe"
_LOCK = threading.Lock()


@dataclass
class Result:
    """Output of one EGHR call."""

    variant: str
    raw: str
    text: str
    english_terms: List[str]
    added_terms: List[str]
    edits: List[Dict[str, Any]] = field(default_factory=list)
    passthrough: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def _terms(text: str) -> List[str]:
    from eghr.metrics import english_terms

    return sorted(english_terms(text))


class Recoverer:
    """Loads one EGHR variant once and applies it to many segments.

    Parameters
    ----------
    variant:
        ``"safe"`` (precision-oriented, recommended for conversational speech),
        ``"full"`` (recall-oriented, for dense technical speech) or
        ``"lean"`` (core method, no language-model or lexicon dependencies).
    use_camelbert:
        Safe only. The published EGHR-Safe uses the CAMeLBERT-DA context check
        (requires ``pip install eghr[safe]``). Set to ``False`` to run Safe without it;
        results then differ slightly from the paper.
    device:
        Device for CAMeLBERT (``"cpu"`` or ``"cuda"``).
    """

    def __init__(self, variant: str = "safe", *, use_camelbert: bool = True, device: str = "cpu"):
        variant = variant.lower()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        self.variant = variant
        self.use_camelbert = use_camelbert
        self.device = device
        if variant == "safe":
            self._init_safe()
        else:
            self._init_lean_full()

    # -- Lean / Full -------------------------------------------------------------------
    def _init_lean_full(self) -> None:
        from eghr.legacy import normalization_monolith as mono
        from eghr.profiles import make_config

        self._mono = mono
        self._profile = "lean" if self.variant == "lean" else "canonical"
        self._cfg = make_config(self._profile, kept_arabic_path=_RES / "kept_arabic_canon_minimum.json")

    def _apply_switches(self) -> None:
        # The engine keeps its mechanism switches in module state; set them for this
        # variant before every call so Lean and Full can be used in one process.
        self._mono.set_phonetic_overrides_enabled(False)
        self._mono.configure_scorer_sensitivity(enable_telemetry=False)
        self._mono.set_mechanism_switches(strict_no_compound_span=self.variant == "lean")

    def _run_lean_full(self, raw: str, translation: str) -> Result:
        mono = self._mono
        rec = {"raw_transcript": raw, "english_translation": translation}
        with _LOCK:
            self._apply_switches()
            stats: Counter = Counter()
            accepted, reasons = mono.Validator(self._cfg).prevalidate(dict(rec), stats=stats)
            out, skipped = (None, True)
            if accepted and translation.strip():
                out, skipped = mono.TextNormalizer(self._cfg).process_record(dict(rec), 1, stats, reporter=None)
        if skipped or not out:
            reason = ";".join(reasons) if not accepted and reasons else ("empty_translation" if not translation.strip() else "unchanged")
            return self._result(raw, raw, passthrough=True, reason=reason)
        return self._result(raw, out["normalized_transcript"])

    # -- Safe --------------------------------------------------------------------------
    def _init_safe(self) -> None:
        if str(_SAFE_DIR) not in sys.path:
            sys.path.insert(0, str(_SAFE_DIR))  # eghr_v6 imports camelbert_gate as a top-level module
        from eghr.safe import eghr_v6

        cfg = eghr_v6.V6Config(enable_camelbert_gate=self.use_camelbert, camel_device=self.device)
        scorer = self._load_camelbert() if self.use_camelbert else None
        self._safe = eghr_v6.EGHRV6Normalizer(
            config=cfg,
            morph_path=_RES / "ARABIC_MORPH_LEXICON.json",
            cmu_path=_RES / "cmudict.dict",
            camel_scorer=scorer,
        )

    def _load_camelbert(self):
        try:
            from huggingface_hub import snapshot_download
            import camelbert_gate
        except ImportError as exc:  # pragma: no cover - depends on optional extras
            raise ImportError(
                "EGHR-Safe with CAMeLBERT needs the optional dependencies: pip install 'eghr[safe]'. "
                "Or use Recoverer('safe', use_camelbert=False)."
            ) from exc
        snap = Path(snapshot_download(CAMELBERT_REPO, revision=CAMELBERT_REVISION))
        camelbert_gate.find_local_camelbert_snapshot = lambda: snap  # pin the paper's snapshot
        return camelbert_gate.CamelBertContextScorer(device=self.device)

    def _run_safe(self, records: Sequence[Dict[str, str]]) -> List[Result]:
        with _LOCK:
            outs = self._safe.normalize_batch([dict(r) for r in records])
        results = []
        for rec, o in zip(records, outs):
            res = self._result(rec["raw_transcript"], o.get("normalized_transcript", rec["raw_transcript"]),
                               passthrough=bool(o.get("v6_passthrough")), reason=str(o.get("v6_reason") or ""))
            res.edits = [dict(a) for a in (o.get("v6_actions") or [])]
            results.append(res)
        return results

    # -- common ------------------------------------------------------------------------
    def _result(self, raw: str, text: str, *, passthrough: bool = False, reason: str = "") -> Result:
        raw_terms, out_terms = set(_terms(raw)), _terms(text)
        return Result(self.variant, raw, text, out_terms, sorted(set(out_terms) - raw_terms),
                      passthrough=passthrough, reason=reason)

    def __call__(self, raw: str, translation: str) -> Result:
        return self.batch([(raw, translation)])[0]

    def batch(self, pairs: Iterable[Sequence[str]]) -> List[Result]:
        """Apply EGHR to ``(raw_transcript, english_translation)`` pairs."""
        recs = [{"raw_transcript": str(r or ""), "english_translation": str(t or "")} for r, t in pairs]
        if self.variant == "safe":
            return self._run_safe(recs)
        return [self._run_lean_full(r["raw_transcript"], r["english_translation"]) for r in recs]


_CACHE: Dict[tuple, Recoverer] = {}


def recover(raw: str, translation: str, variant: str = "safe", **kwargs: Any) -> Result:
    """Recover English words in one segment. Engines are cached between calls."""
    key = (variant.lower(), tuple(sorted(kwargs.items())))
    if key not in _CACHE:
        _CACHE[key] = Recoverer(variant, **kwargs)
    return _CACHE[key](raw, translation)
