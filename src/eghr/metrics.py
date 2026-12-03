"""English-term F1, the primary metric of the EGHR article.

For segment i, Y_i is the set of distinct English words in the reference and P_i the set
of distinct Latin-script words in the system output, after the same normalization.
Precision, recall and F1 are computed per segment and averaged; a segment with
Y_i = P_i = {} scores 1, and a segment with exactly one empty set scores 0. An English
word written in Arabic script does not count.

The token extraction is the one used for the published scores
(``eghr.core.tokenization.extract_en_tokens`` and ``eghr.eval.gold_evaluation.split_tokens``).
Corpus-specific reference cleaning (e.g. ArzEn tags) is not included here.
"""
from __future__ import annotations

from typing import FrozenSet, Iterable, Sequence, Tuple

__all__ = ["english_terms", "segment_f1", "term_f1"]


def english_terms(text: str) -> FrozenSet[str]:
    """Distinct normalized Latin-script words of a transcript."""
    from eghr.core.tokenization import extract_en_tokens
    from eghr.eval.gold_evaluation import split_tokens

    found = sorted(extract_en_tokens(str(text or ""), frozenset()))
    return frozenset(split_tokens(";".join(found)))


def segment_f1(prediction: Iterable[str], reference: Iterable[str]) -> float:
    """F1 between two word sets (both empty -> 1.0)."""
    p, g = frozenset(prediction), frozenset(reference)
    if not p and not g:
        return 1.0
    tp = len(p & g)
    return 2 * tp / (len(p) + len(g)) if tp else 0.0


def term_f1(outputs: Sequence[str], references: Sequence[Iterable[str]]) -> Tuple[float, list]:
    """Mean English-term F1 over segments.

    ``outputs`` are system transcripts; ``references`` are the reference English word
    sets (or reference transcripts, which are converted with :func:`english_terms`).
    Returns the mean and the per-segment scores.
    """
    if len(outputs) != len(references):
        raise ValueError("outputs and references must have the same length")
    scores = []
    for out, ref in zip(outputs, references):
        gold = english_terms(ref) if isinstance(ref, str) else frozenset(ref)
        scores.append(segment_f1(english_terms(out), gold))
    return (sum(scores) / len(scores) if scores else 0.0), scores
