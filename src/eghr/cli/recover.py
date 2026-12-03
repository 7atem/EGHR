"""Command line: apply an EGHR variant to a JSONL file or to one segment.

    eghr --raw "ونوع معين من الابليكيشن" --translation "a specific type of application"
    eghr --input segments.jsonl --output recovered.jsonl --variant safe

Each input line needs ``raw_transcript`` and ``english_translation``; all other fields
are copied to the output, which adds ``eghr_text``, ``eghr_added_terms`` and ``eghr_edits``.
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="eghr", description="Evidence-Grounded English Word Recovery")
    ap.add_argument("--variant", default="safe", choices=["safe", "full", "lean"])
    ap.add_argument("--no-camelbert", action="store_true", help="Safe only: skip the CAMeLBERT context check")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--raw", help="raw Arabic-script transcript of one segment")
    ap.add_argument("--translation", help="English translation of the same segment")
    ap.add_argument("--input", help="JSONL with raw_transcript and english_translation")
    ap.add_argument("--output", help="output JSONL (default: stdout)")
    args = ap.parse_args(argv)

    from eghr.api import Recoverer

    kw = {"use_camelbert": not args.no_camelbert, "device": args.device} if args.variant == "safe" else {}
    rec = Recoverer(args.variant, **kw)

    if args.raw is not None:
        r = rec(args.raw, args.translation or "")
        print(r.text)
        if r.added_terms:
            print("added:", ", ".join(r.added_terms), file=sys.stderr)
        return 0
    if not args.input:
        ap.error("give --raw/--translation or --input")

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    results = rec.batch([(r.get("raw_transcript", ""), r.get("english_translation", "")) for r in rows])
    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    for row, r in zip(rows, results):
        row.update(eghr_variant=r.variant, eghr_text=r.text, eghr_added_terms=r.added_terms, eghr_edits=r.edits)
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.output:
        out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
