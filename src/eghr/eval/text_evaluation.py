#!/usr/bin/env python3
"""
Text-only edit-rate evaluator (no audio decoding).

What it computes:
- Edit-WER: Levenshtein edit-distance at WORD level, normalized by #ref words.
- Edit-CER: Levenshtein edit-distance at CHAR level, normalized by #ref chars.
  (default KEEPS spaces, to reflect boundary edits; use --cer_ignore_spaces to ignore them)

Important:
- These are *text transformation* edit rates.
- They become true ASR WER/CER only if `ref_field` is human gold.

Use cases:

1) Compare two fields inside the SAME JSONL manifest (common for EGHR runs):
   python run_text_evaluation_only_v4.py \
     --manifest path/to/manifest.jsonl \
     --ref_field raw_transcript \
     --hyp_field normalized_transcript \
     --label FULL \
     --out_json results.json \
     --out_csv per_sample.csv \
     --out_summary_csv summary_table.csv \
     --dump_examples 10

2) Compare fields across TWO JSONL files (useful for ablation-vs-full comparisons):
   python run_text_evaluation_only_v4.py \
     --ref_manifest normalized_output_FULL.jsonl \
     --hyp_manifest normalized_output_no_phonetic.jsonl \
     --join_key audio_filepath \
     --ref_field normalized_transcript \
     --hyp_field normalized_transcript \
     --label FULL_vs_no_phonetic \
     --subset cs_ref \
     --out_json results.json \
     --out_csv per_sample.csv \
     --out_summary_csv summary_table.csv \
     --dump_examples 10

Subsets (optional):
- (NEW v3) You can anchor the subset to a third manifest (stable keyset across runs)
  using --subset_manifest plus --subset_ref_field/--subset_hyp_field.

- all (default): no filtering
- cs_ref: code-switched in REF (has Arabic + Latin)
- cs_hyp: code-switched in HYP
- cs_either: code-switched in either
- ar_only_ref: Arabic-only in REF (Arabic present, no Latin)
- en_only_ref: English-only in REF (Latin present, no Arabic)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Optional


# ---------------- IO ----------------

def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise RuntimeError(f"Invalid JSONL at {path} line {ln}: {e}") from e
    return rows


def _collapse_ws(s: str) -> str:
    return " ".join(str(s).strip().split())


def _get_text(row: Dict[str, Any], field: str) -> str:
    val = row.get(field, "")
    if val is None:
        return ""
    return str(val)


def _pick_key(row: Dict[str, Any], fallback_idx: int) -> str:
    # Prefer stable keys if present
    for k in ("audio_filepath", "id", "rid", "uid", "path"):
        if k in row and row[k]:
            return str(row[k])
    return f"row_{fallback_idx}"


def _build_join_map(rows: List[Dict[str, Any]], join_key: str) -> Tuple[Dict[str, Dict[str, Any]], int]:
    m: Dict[str, Dict[str, Any]] = {}
    dups = 0
    for r in rows:
        k = r.get(join_key)
        if k is None:
            continue
        ks = str(k)
        if ks in m:
            dups += 1
        m[ks] = r  # last write wins
    return m, dups


# ---------------- tokenization ----------------

def _tokenize_words(s: str) -> List[str]:
    s = _collapse_ws(s)
    return s.split(" ") if s else []


def _tokenize_chars(s: str, ignore_spaces: bool) -> List[str]:
    s = str(s).strip()
    if ignore_spaces:
        s = s.replace(" ", "")
    return list(s)


def _has_arabic(s: str) -> bool:
    # Arabic blocks: ؀-ۿ plus supplement ranges commonly seen.
    for ch in s:
        o = ord(ch)
        if (0x0600 <= o <= 0x06FF) or (0x0750 <= o <= 0x077F) or (0x08A0 <= o <= 0x08FF):
            return True
    return False


def _has_latin(s: str) -> bool:
    for ch in s:
        o = ord(ch)
        if (0x0041 <= o <= 0x005A) or (0x0061 <= o <= 0x007A):
            return True
    return False


def _subset_keep(subset: str, ref: str, hyp: str) -> bool:
    if subset == "all":
        return True

    ref_ar, ref_la = _has_arabic(ref), _has_latin(ref)
    hyp_ar, hyp_la = _has_arabic(hyp), _has_latin(hyp)

    if subset == "cs_ref":
        return ref_ar and ref_la
    if subset == "cs_hyp":
        return hyp_ar and hyp_la
    if subset == "cs_either":
        return (ref_ar and ref_la) or (hyp_ar and hyp_la)
    if subset == "ar_only_ref":
        return ref_ar and (not ref_la)
    if subset == "en_only_ref":
        return ref_la and (not ref_ar)

    raise ValueError(f"Unknown subset: {subset}")


def _build_subset_keyset(
    subset_manifest: Optional[Path],
    subset: str,
    join_key: str,
    subset_ref_field: str,
    subset_hyp_field: str,
    skip_empty_ref: bool,
    skip_empty_hyp: bool,
) -> Optional[set[str]]:
    """If subset_manifest is provided, return a set of join_key values to KEEP.

    This lets you keep the *same* subset population across runs even if
    the evaluation ref/hyp fields differ (e.g., RAW_vs_* uses raw_transcript as ref,
    while FULL_vs_* uses normalized_transcript as ref).

    If subset_manifest is None, return None (no keyset filtering).
    """
    if subset_manifest is None:
        return None

    rows = _read_jsonl(subset_manifest)
    keep: set[str] = set()
    for r in rows:
        k = r.get(join_key)
        if k is None:
            continue
        ks = str(k)

        ref = _get_text(r, subset_ref_field)
        hyp = _get_text(r, subset_hyp_field)

        if skip_empty_ref and not ref.strip():
            continue
        if skip_empty_hyp and not hyp.strip():
            continue
        if not _subset_keep(subset, ref, hyp):
            continue

        keep.add(ks)

    return keep


# ---------------- edit distance ----------------

def _edit_distance(a: List[str], b: List[str]) -> int:
    """Levenshtein edit distance using O(min(n,m)) memory."""
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    # Ensure b is shorter for memory
    if len(b) > len(a):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    vals = sorted(vals)
    if p <= 0:
        return vals[0]
    if p >= 100:
        return vals[-1]
    k = (len(vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return vals[int(k)]
    d0 = vals[f] * (c - k)
    d1 = vals[c] * (k - f)
    return d0 + d1


@dataclass
class SampleScore:
    key: str
    ref: str
    hyp: str
    ref_words: int
    hyp_words: int
    word_edits: int
    sample_edit_wer: float
    ref_chars: int
    hyp_chars: int
    char_edits: int
    sample_edit_cer: float


def evaluate(
    pairs: Iterable[Tuple[str, str, str]],
    cer_ignore_spaces: bool = True,
) -> Tuple[Dict[str, Any], List[SampleScore]]:
    samples: List[SampleScore] = []

    total_ref_words = 0
    total_word_edits = 0
    total_ref_chars = 0
    total_char_edits = 0

    changed_samples = 0

    for key, ref, hyp in pairs:
        ref = _collapse_ws(ref)
        hyp = _collapse_ws(hyp)

        w_ref = _tokenize_words(ref)
        w_hyp = _tokenize_words(hyp)

        c_ref = _tokenize_chars(ref, ignore_spaces=cer_ignore_spaces)
        c_hyp = _tokenize_chars(hyp, ignore_spaces=cer_ignore_spaces)

        word_ed = _edit_distance(w_ref, w_hyp)
        char_ed = _edit_distance(c_ref, c_hyp)

        ref_words = len(w_ref)
        ref_chars = len(c_ref)

        sample_edit_wer = (word_ed / ref_words) if ref_words > 0 else 0.0
        sample_edit_cer = (char_ed / ref_chars) if ref_chars > 0 else 0.0

        if word_ed > 0 or char_ed > 0:
            changed_samples += 1

        samples.append(
            SampleScore(
                key=key,
                ref=ref,
                hyp=hyp,
                ref_words=ref_words,
                hyp_words=len(w_hyp),
                word_edits=word_ed,
                sample_edit_wer=sample_edit_wer,
                ref_chars=ref_chars,
                hyp_chars=len(c_hyp),
                char_edits=char_ed,
                sample_edit_cer=sample_edit_cer,
            )
        )

        total_ref_words += ref_words
        total_word_edits += word_ed
        total_ref_chars += ref_chars
        total_char_edits += char_ed

    edit_wer = (total_word_edits / total_ref_words) if total_ref_words > 0 else 0.0
    edit_cer = (total_char_edits / total_ref_chars) if total_ref_chars > 0 else 0.0

    # distribution stats
    wer_vals = [s.sample_edit_wer for s in samples]
    cer_vals = [s.sample_edit_cer for s in samples]

    summary = {
        "num_samples": len(samples),
        "changed_samples": changed_samples,
        "changed_pct": (changed_samples / len(samples) * 100.0) if samples else 0.0,

        "total_ref_words": total_ref_words,
        "total_word_edits": total_word_edits,
        "edit_wer": edit_wer,

        "total_ref_chars": total_ref_chars,
        "total_char_edits": total_char_edits,
        "edit_cer": edit_cer,

        "cer_ignore_spaces": cer_ignore_spaces,

        "sample_edit_wer_mean": (sum(wer_vals) / len(wer_vals)) if wer_vals else 0.0,
        "sample_edit_wer_median": _percentile(wer_vals, 50),
        "sample_edit_wer_p90": _percentile(wer_vals, 90),

        "sample_edit_cer_mean": (sum(cer_vals) / len(cer_vals)) if cer_vals else 0.0,
        "sample_edit_cer_median": _percentile(cer_vals, 50),
        "sample_edit_cer_p90": _percentile(cer_vals, 90),
    }
    return summary, samples


def main() -> None:
    ap = argparse.ArgumentParser(description="Text-only edit-rate evaluator (Edit-WER/Edit-CER).")

    ap.add_argument("--label", type=str, default="", help="Run label (stored in outputs; useful for summary tables).")

    ap.add_argument("--manifest", type=str, default=None, help="JSONL containing both ref_field and hyp_field.")
    ap.add_argument("--ref_manifest", type=str, default=None, help="JSONL providing reference records (join mode).")
    ap.add_argument("--hyp_manifest", type=str, default=None, help="JSONL providing hypothesis records (join mode).")
    ap.add_argument("--join_key", type=str, default="audio_filepath", help="Key to join in join mode (default: audio_filepath).")
    ap.add_argument("--allow_duplicate_join_keys", action="store_true", help="Allow duplicate join keys in join mode. Default is fail-fast to avoid silent last-write-wins metric drift.")

    ap.add_argument("--ref_field", type=str, required=True, help="Field name for reference transcript.")
    ap.add_argument("--hyp_field", type=str, required=True, help="Field name for hypothesis transcript.")
    ap.add_argument("--subset", type=str, default="all",
                    choices=["all", "cs_ref", "cs_hyp", "cs_either", "ar_only_ref", "en_only_ref"],
                    help="Optional subset filter (default: all).")

    # Subset anchoring / stable keysets across different ref/hyp choices
    ap.add_argument("--subset_manifest", type=str, default=None,
                    help="Optional JSONL used ONLY to decide which keys belong to the subset (stable keyset).")
    ap.add_argument("--subset_join_key", type=str, default=None,
                    help="Key field used when reading subset_manifest (defaults to --join_key if set, else audio_filepath).")
    ap.add_argument("--subset_ref_field", type=str, default=None,
                    help="Field in subset_manifest (or current row) used as 'ref' for subset logic (defaults to --ref_field).")
    ap.add_argument("--subset_hyp_field", type=str, default=None,
                    help="Field in subset_manifest (or current row) used as 'hyp' for subset logic (defaults to --hyp_field).")

    ap.add_argument("--limit", type=int, default=None, help="Limit evaluated samples (after filtering).")
    ap.add_argument("--skip_empty_ref", action="store_true", help="Skip samples with empty reference text.")
    ap.add_argument("--skip_empty_hyp", action="store_true", help="Skip samples with empty hypothesis text.")
    # CER space handling (v4 default: KEEP spaces; use --cer_ignore_spaces to ignore them)
    ap.add_argument("--cer_ignore_spaces", action="store_true",
                    help="If set, compute CER after removing spaces (legacy v2/v3 behavior).")
    # Back-compat: legacy flag (default already keeps spaces)
    ap.add_argument("--cer_keep_spaces", action="store_true",
                    help="(Legacy) Keep spaces when computing CER. Default already keeps spaces.")
    ap.add_argument("--out_csv", type=str, default=None, help="Write per-sample CSV to this path.")
    ap.add_argument("--out_summary_csv", type=str, default=None,
                    help="Append one summary row to a CSV (creates header if missing).")

    ap.add_argument("--out_json", type=str, default=None,
                    help="Write the run summary JSON to this path (optional).")

    ap.add_argument("--dump_examples", type=int, default=0, help="Print N worst Edit-WER examples to stdout.")

    args = ap.parse_args()

    cer_ignore_spaces = bool(getattr(args, 'cer_ignore_spaces', False))
    # legacy: if someone still passes --cer_keep_spaces, keep wins
    if getattr(args, 'cer_keep_spaces', False):
        cer_ignore_spaces = False

    # v3: subset anchoring
    subset_ref_field = args.subset_ref_field or args.ref_field
    subset_hyp_field = args.subset_hyp_field or args.hyp_field
    subset_join_key = args.subset_join_key or (args.join_key if args.join_key else "audio_filepath")
    subset_keyset = _build_subset_keyset(
        Path(args.subset_manifest) if args.subset_manifest else None,
        args.subset,
        subset_join_key,
        subset_ref_field,
        subset_hyp_field,
        args.skip_empty_ref,
        args.skip_empty_hyp,
    )


    # --- build pairs ---
    if args.manifest:
        if args.ref_manifest or args.hyp_manifest:
            raise SystemExit("Use either --manifest OR (--ref_manifest and --hyp_manifest), not both.")
        rows = _read_jsonl(Path(args.manifest))

        def iter_pairs():
            n = 0
            for i, r in enumerate(rows):
                key = _pick_key(r, i)
                ref = _get_text(r, args.ref_field)
                hyp = _get_text(r, args.hyp_field)

                if args.skip_empty_ref and not ref.strip():
                    continue
                if args.skip_empty_hyp and not hyp.strip():
                    continue
                # v4: anchored subset keyset (if provided) defines membership; skip _subset_keep checks
                if subset_keyset is not None:
                    jk = r.get(subset_join_key)
                    if jk is None or str(jk) not in subset_keyset:
                        continue
                else:
                    subset_ref = _get_text(r, subset_ref_field)
                    subset_hyp = _get_text(r, subset_hyp_field)
                    if not _subset_keep(args.subset, subset_ref, subset_hyp):
                        continue

                yield (key, ref, hyp)
                n += 1
                if args.limit is not None and n >= args.limit:
                    break

        summary, samples = evaluate(iter_pairs(), cer_ignore_spaces=cer_ignore_spaces)
        summary["mode"] = "single_manifest"

    else:
        if not (args.ref_manifest and args.hyp_manifest):
            raise SystemExit("Provide --manifest OR both --ref_manifest and --hyp_manifest.")
        ref_rows = _read_jsonl(Path(args.ref_manifest))
        hyp_rows = _read_jsonl(Path(args.hyp_manifest))

        ref_map, ref_dups = _build_join_map(ref_rows, args.join_key)
        hyp_map, hyp_dups = _build_join_map(hyp_rows, args.join_key)

        if (ref_dups or hyp_dups) and not args.allow_duplicate_join_keys:
            raise SystemExit(
                f"Duplicate join_key rows detected for '{args.join_key}' "
                f"(ref duplicates={ref_dups}, hyp duplicates={hyp_dups}). "
                "Re-run with --allow_duplicate_join_keys only if you intentionally want last-write-wins behavior."
            )
        overlap = sorted(set(ref_map.keys()) & set(hyp_map.keys()))
        missing_in_hyp = sorted(set(ref_map.keys()) - set(hyp_map.keys()))
        missing_in_ref = sorted(set(hyp_map.keys()) - set(ref_map.keys()))

        def iter_pairs():
            n = 0
            for k in overlap:
                rr = ref_map[k]
                hr = hyp_map[k]
                ref = _get_text(rr, args.ref_field)
                hyp = _get_text(hr, args.hyp_field)

                if args.skip_empty_ref and not ref.strip():
                    continue
                if args.skip_empty_hyp and not hyp.strip():
                    continue
                # v4: anchored subset keyset (if provided) defines membership; skip _subset_keep checks
                if subset_keyset is not None:
                    if k not in subset_keyset:
                        continue
                else:
                    subset_ref = _get_text(rr, subset_ref_field)
                    subset_hyp = _get_text(hr, subset_hyp_field)
                    if not _subset_keep(args.subset, subset_ref, subset_hyp):
                        continue

                yield (k, ref, hyp)
                n += 1
                if args.limit is not None and n >= args.limit:
                    break

        summary, samples = evaluate(iter_pairs(), cer_ignore_spaces=cer_ignore_spaces)
        summary.update({
            "mode": "join_two_manifests",
            "join_key": args.join_key,
            "num_ref_rows": len(ref_rows),
            "num_hyp_rows": len(hyp_rows),
            "num_overlap_keys": len(overlap),
            "num_missing_in_hyp": len(missing_in_hyp),
            "num_missing_in_ref": len(missing_in_ref),
            "ref_duplicates_on_join_key": ref_dups,
            "hyp_duplicates_on_join_key": hyp_dups,
        })

    if args.label:
        summary["label"] = args.label
    summary["subset"] = args.subset

    if subset_keyset is not None:
        summary.update({
            "subset_manifest": str(args.subset_manifest),
            "subset_join_key": subset_join_key,
            "subset_ref_field": subset_ref_field,
            "subset_hyp_field": subset_hyp_field,
            "subset_keyset_size": len(subset_keyset),
        })


    # Sort samples by Edit-WER descending
    samples_sorted = sorted(samples, key=lambda s: s.sample_edit_wer, reverse=True)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.dump_examples and args.dump_examples > 0:
        print("\nWorst examples (by sample Edit-WER):")
        for s in samples_sorted[: args.dump_examples]:
            print(f"\n[{s.key}] sample_EditWER={s.sample_edit_wer:.3f}  sample_EditCER={s.sample_edit_cer:.3f}")
            print(f"REF: {s.ref}")
            print(f"HYP: {s.hyp}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.out_csv:
        p = Path(args.out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "key",
                "ref_words",
                "hyp_words",
                "word_edits",
                "sample_edit_wer",
                "ref_chars",
                "hyp_chars",
                "char_edits",
                "sample_edit_cer",
                "ref",
                "hyp",
            ])
            for s in samples_sorted:
                w.writerow([
                    s.key,
                    s.ref_words,
                    s.hyp_words,
                    s.word_edits,
                    f"{s.sample_edit_wer:.6f}",
                    s.ref_chars,
                    s.hyp_chars,
                    s.char_edits,
                    f"{s.sample_edit_cer:.6f}",
                    s.ref,
                    s.hyp,
                ])

    if args.out_summary_csv:
        p = Path(args.out_summary_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        header = [
            "label",
            "subset",
            "num_samples",
            "changed_samples",
            "changed_pct",
            "edit_wer",
            "edit_cer",
            "sample_edit_wer_mean",
            "sample_edit_wer_median",
            "sample_edit_wer_p90",
            "sample_edit_cer_mean",
            "sample_edit_cer_median",
            "sample_edit_cer_p90",
        ]
        write_header = not p.exists() or p.stat().st_size == 0
        with p.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(header)
            w.writerow([
                summary.get("label", args.label or ""),
                summary.get("subset", args.subset),
                summary.get("num_samples", 0),
                summary.get("changed_samples", 0),
                f"{summary.get('changed_pct', 0.0):.3f}",
                f"{summary.get('edit_wer', 0.0):.6f}",
                f"{summary.get('edit_cer', 0.0):.6f}",
                f"{summary.get('sample_edit_wer_mean', 0.0):.6f}",
                f"{summary.get('sample_edit_wer_median', 0.0):.6f}",
                f"{summary.get('sample_edit_wer_p90', 0.0):.6f}",
                f"{summary.get('sample_edit_cer_mean', 0.0):.6f}",
                f"{summary.get('sample_edit_cer_median', 0.0):.6f}",
                f"{summary.get('sample_edit_cer_p90', 0.0):.6f}",
            ])


if __name__ == "__main__":
    main()
