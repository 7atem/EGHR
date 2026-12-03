#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
One-command, deterministic evaluation for the EGHR gold subset.

This evaluator uses set-based unique-token comparison within each row. Repeated tokens
inside the same utterance are collapsed before TP/FP/FN are computed.

Inputs:
  1) normalized_output.jsonl  (must contain 'audio_filepath' at minimum)
  2) gold_subset.xlsx/jsonl   (must contain 'gold_final' and 'audio_filepath')

Outputs (under --out_dir):
  - gold_eval_<tag>.xlsx with:
      summary (micro/macro + bootstrap 95% CI)
      detailed_raw_en_all / detailed_norm_en_all (row-level TP/FP/FN + token lists)
      top_fp_* / top_fn_* (token frequency)
      error_categories_* (simple token-type breakdown)
  - detailed_raw_en_all.csv, detailed_norm_en_all.csv
  - summary.json

This script is intentionally "boring": fixed seed, fixed bootstrap settings, no randomness unless you change flags.
"""

import argparse
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd


STOPWORDS = set("""
a an the and or for to of in on at by with from as is are was were be been being
if then else this that these those it its it's you your we our they their he she i me my
""".split())


def normalize_token(tok: str) -> str:
    tok = tok.strip()
    if not tok:
        return ""
    tok = tok.replace("’","'").replace("‘","'").replace("“",'"').replace("”",'"')
    tok = tok.lower()
    tok = re.sub(r"^[^\w]+|[^\w]+$", "", tok, flags=re.UNICODE)  # strip punctuation at ends
    tok = re.sub(r"\s+", "", tok)  # remove internal whitespace
    return tok


def split_tokens(s):
    if s is None:
        return []
    # pandas NaN
    try:
        if isinstance(s, float) and np.isnan(s):
            return []
    except Exception:
        pass

    s = str(s).strip()
    if not s:
        return []

    if ";" in s:
        parts = s.split(";")
    elif "," in s and len(s.split(",")) > 1:
        parts = s.split(",")
    else:
        parts = re.split(r"\s+", s)

    toks = [normalize_token(p) for p in parts]
    return [t for t in toks if t]


def _token_edit_distance(a: list[str], b: list[str]) -> int:
    """Levenshtein edit distance at the token level using O(min(n,m)) memory."""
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


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Length of the longest common token subsequence using linear memory."""
    if len(b) > len(a):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for index, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    return previous[-1]


def _token_sequence_metrics(pred_tokens: list[str], gold_tokens: list[str]) -> dict:
    ed = _token_edit_distance(pred_tokens, gold_tokens)
    matched = _lcs_length(pred_tokens, gold_tokens)
    token_edit_precision = matched / len(pred_tokens) if pred_tokens else (1.0 if not gold_tokens else 0.0)
    token_edit_recall = matched / len(gold_tokens) if gold_tokens else 1.0
    if (token_edit_precision + token_edit_recall) > 0:
        token_edit_f1 = 2 * token_edit_precision * token_edit_recall / (token_edit_precision + token_edit_recall)
    else:
        token_edit_f1 = 0.0
    return {
        "token_edit_distance": ed,
        "ordered_matches": matched,
        "token_error_rate": float(ed / len(gold_tokens)) if gold_tokens else (0.0 if not pred_tokens else 1.0),
        "token_edit_precision": float(token_edit_precision),
        "token_edit_recall": float(token_edit_recall),
        "token_edit_f1": float(token_edit_f1),
    }


def summarize_sequence(detail_mode: pd.DataFrame) -> dict:
    """Aggregate sequence metrics for one prediction mode only."""
    matched = int(detail_mode["ordered_matches"].sum())
    predicted = int(detail_mode["sequence_pred_count"].sum())
    gold = int(detail_mode["sequence_gold_count"].sum())
    edits = int(detail_mode["token_edit_distance"].sum())
    micro_precision = matched / predicted if predicted else (1.0 if gold == 0 else 0.0)
    micro_recall = matched / gold if gold else 1.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )
    return {
        "mean_token_edit_precision": float(detail_mode["token_edit_precision"].mean()),
        "mean_token_edit_recall": float(detail_mode["token_edit_recall"].mean()),
        "mean_token_edit_f1": float(detail_mode["token_edit_f1"].mean()),
        "micro_token_edit_precision": float(micro_precision),
        "micro_token_edit_recall": float(micro_recall),
        "micro_token_edit_f1": float(micro_f1),
        "micro_token_error_rate": float(edits / gold) if gold else (0.0 if predicted == 0 else 1.0),
        "ordered_matches": matched,
        "predicted_tokens": predicted,
        "gold_tokens": gold,
        "token_edits": edits,
    }


def compute_row_metrics(pred_tokens, gold_tokens):
    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(gold_set) == 0 else 0.0)
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    exact = 1 if pred_set == gold_set else 0

    return tp, fp, fn, prec, rec, f1, exact, pred_set, gold_set


def summarize(detail_mode: pd.DataFrame):
    TP = detail_mode["tp"].sum()
    FP = detail_mode["fp"].sum()
    FN = detail_mode["fn"].sum()

    prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    rec  = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    exact = float(detail_mode["exact_match"].mean())
    macro_p = float(detail_mode["precision"].mean())
    macro_r = float(detail_mode["recall"].mean())
    macro_f1 = float(detail_mode["f1"].mean())

    return {
        "TP": int(TP), "FP": int(FP), "FN": int(FN),
        "micro_precision": float(prec),
        "micro_recall": float(rec),
        "micro_f1": float(f1),
        "exact_match_rate": exact,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "n_rows": int(len(detail_mode)),
    }


def bootstrap_ci(detail_mode: pd.DataFrame, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    arr = detail_mode[["tp", "fp", "fn", "exact_match"]].to_numpy(dtype=float)
    n = arr.shape[0]

    metrics = np.zeros((n_boot, 4), dtype=float)  # prec, rec, f1, exact
    for b in range(n_boot):
        idxs = rng.integers(0, n, size=n)
        sample = arr[idxs]

        TP = sample[:, 0].sum()
        FP = sample[:, 1].sum()
        FN = sample[:, 2].sum()

        prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        rec  = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        exact = float(sample[:, 3].mean())

        metrics[b] = (prec, rec, f1, exact)

    lo = np.percentile(metrics, 2.5, axis=0)
    hi = np.percentile(metrics, 97.5, axis=0)

    return {
        "micro_precision_ci": (float(lo[0]), float(hi[0])),
        "micro_recall_ci": (float(lo[1]), float(hi[1])),
        "micro_f1_ci": (float(lo[2]), float(hi[2])),
        "exact_match_ci": (float(lo[3]), float(hi[3])),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def top_tokens(detail_mode: pd.DataFrame, col: str, topn: int):
    c = Counter()
    for s in detail_mode[col].fillna(""):
        for t in split_tokens(s):
            c[t] += 1
    return pd.DataFrame(c.most_common(topn), columns=["token", "count"])


def token_category(tok: str) -> str:
    if not tok:
        return "empty"
    if tok in STOPWORDS:
        return "stopword"
    # Tokens are lowercased during normalization, so true uppercase detection is unavailable here.
    # Keep a narrow acronym-like bucket for short technical alpha forms that are not stopwords.
    if tok.isalpha() and 2 <= len(tok) <= 6 and tok not in STOPWORDS and tok in {"api", "cli", "cpu", "gpu", "ram", "json", "xml", "sql", "html", "css", "http", "https", "ssh", "tcp", "udp", "dns", "ip", "ui", "ux", "ai", "ml", "os"}:
        return "acronym"
    if re.fullmatch(r"\d+", tok):
        return "number"
    if any(ch.isdigit() for ch in tok):
        return "alnum"
    if "-" in tok or "_" in tok:
        return "compound"
    if tok.isalpha() and len(tok) <= 3:
        return "short"
    if tok.isalpha() and len(tok) >= 12:
        return "long"
    return "other"


def category_breakdown(detail_mode: pd.DataFrame):
    fp_counts = Counter()
    fn_counts = Counter()

    for _, r in detail_mode.iterrows():
        for t in split_tokens(r["fp_tokens"]):
            fp_counts[token_category(t)] += 1
        for t in split_tokens(r["fn_tokens"]):
            fn_counts[token_category(t)] += 1

    cats = sorted(set(fp_counts.keys()) | set(fn_counts.keys()))
    rows = []
    for c in cats:
        rows.append({"category": c, "fp_count": fp_counts.get(c, 0), "fn_count": fn_counts.get(c, 0)})

    return pd.DataFrame(rows).sort_values(["fn_count", "fp_count"], ascending=False)


def resolve_prediction_columns(
    columns,
    prediction_source: str,
    gold_has_raw_en_all: bool,
    gold_has_norm_en_all: bool,
    norm_has_raw_en_all: bool,
    norm_has_norm_en_all: bool,
):
    """Return column names for the explicitly requested prediction source."""
    columns = set(columns)
    if prediction_source == "jsonl_en_fields":
        if "raw_en_all__norm" in columns and "norm_en_all__norm" in columns:
            return "raw_en_all__norm", "norm_en_all__norm"
        if (
            norm_has_raw_en_all
            and norm_has_norm_en_all
            and not gold_has_raw_en_all
            and not gold_has_norm_en_all
            and "raw_en_all" in columns
            and "norm_en_all" in columns
        ):
            return "raw_en_all", "norm_en_all"
        raise RuntimeError(
            "prediction_source=jsonl_en_fields requires raw_en_all and norm_en_all "
            "in --normalized_jsonl. Regenerate or enrich the JSONL first."
        )

    if prediction_source == "gold_workbook_pred_cols":
        if "raw_en_all__gold" in columns and "norm_en_all__gold" in columns:
            return "raw_en_all__gold", "norm_en_all__gold"
        if (
            gold_has_raw_en_all
            and gold_has_norm_en_all
            and not norm_has_raw_en_all
            and not norm_has_norm_en_all
            and "raw_en_all" in columns
            and "norm_en_all" in columns
        ):
            return "raw_en_all", "norm_en_all"
        raise RuntimeError(
            "prediction_source=gold_workbook_pred_cols requires raw_en_all and "
            "norm_en_all in --gold_xlsx."
        )

    if prediction_source == "transcript_fallback":
        if "raw_transcript__norm" in columns and "normalized_transcript__norm" in columns:
            return "raw_transcript__norm", "normalized_transcript__norm"
        raise RuntimeError(
            "prediction_source=transcript_fallback requires raw_transcript and "
            "normalized_transcript in --normalized_jsonl."
        )

    raise RuntimeError(f"Unsupported prediction_source: {prediction_source}")


def find_gold_sheet(xlsx_path: str) -> str:
    """Choose the evaluation sheet conservatively to avoid silent workbook drift."""
    try:
        xl = pd.ExcelFile(xlsx_path)
        non_meta = [name for name in xl.sheet_names if name.lower() not in {"meta", "metadata"}]
        if len(non_meta) == 1:
            return non_meta[0]
        gold_like = [name for name in non_meta if "gold_subset" in name.lower()]
        if len(gold_like) == 1:
            return gold_like[0]
        raise RuntimeError(
            "Ambiguous gold workbook sheets. Please pass --gold_sheet explicitly. "
            f"Available sheets: {xl.sheet_names}"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to open gold xlsx: {xlsx_path} ({e})")


def load_gold_table(path: str, sheet: str | None = None) -> tuple[pd.DataFrame, str | None]:
    """Load an immutable Gold table from XLSX or JSONL."""
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".xlsx":
        resolved_sheet = sheet or find_gold_sheet(path)
        return pd.read_excel(path, sheet_name=resolved_sheet), resolved_sheet
    if suffix == ".jsonl":
        records = []
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Invalid Gold JSONL at line {line_number}: {path} ({exc})"
                    ) from exc
        if not records:
            raise RuntimeError(f"Gold JSONL contains no records: {path}")
        return pd.DataFrame(records), None
    raise RuntimeError(f"Unsupported Gold format: {path}; expected .xlsx or .jsonl")


def select_evaluable_gold(frame: pd.DataFrame) -> pd.DataFrame:
    """Retain verified negative examples as well as non-empty positive labels."""
    nonempty = frame["gold_final"].notna() & frame["gold_final"].astype(str).str.strip().ne("")
    # ``audio_verified`` is the locked Gold-300's verification column; it
    # carries the same meaning as ``has_gold_verification`` (a reviewer
    # confirmed the audio and its empty label is a deliberate negative).
    verification_column = next(
        (name for name in ("has_gold_verification", "audio_verified") if name in frame.columns),
        None,
    )
    if verification_column is None:
        return frame[nonempty].copy()

    verified = frame[verification_column].apply(
        lambda value: (
            bool(value)
            if isinstance(value, (bool, np.bool_))
            else str(value).strip().lower() in {"1", "true", "yes", "y", "verified"}
        )
    )
    selected = frame[verified | nonempty].copy()
    selected["gold_final"] = selected["gold_final"].fillna("")
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normalized_jsonl", required=True, help="normalized_output_*.jsonl (must contain audio_filepath)")
    gold_group = ap.add_mutually_exclusive_group(required=True)
    gold_group.add_argument("--gold_xlsx", help="gold subset xlsx (must contain audio_filepath + gold_final)")
    gold_group.add_argument("--gold_jsonl", help="gold subset JSONL (must contain audio_filepath + gold_final)")
    ap.add_argument("--gold_sheet", default=None, help="optional: sheet name inside gold workbook")
    ap.add_argument("--out_dir", default="gold_eval_out", help="output directory")
    ap.add_argument(
        "--skip_xlsx",
        action="store_true",
        help="Write JSON/CSV results only; useful in headless reproducibility runs.",
    )
    ap.add_argument("--tag", default="V111_GOLD200", help="tag for output file naming")
    ap.add_argument("--bootstrap_n", type=int, default=4000, help="bootstrap samples for 95%% CI")
    ap.add_argument("--seed", type=int, default=1337, help="random seed for bootstrap")
    ap.add_argument("--topn", type=int, default=50, help="top-N tokens for FP/FN frequency sheets")
    ap.add_argument(
        "--prediction_source",
        choices=["jsonl_en_fields", "gold_workbook_pred_cols", "transcript_fallback"],
        default="jsonl_en_fields",
        help=(
            "Source for raw_en_all/norm_en_all predictions. Default requires explicit "
            "English-token fields in --normalized_jsonl."
        ),
    )
    ap.add_argument("--prefer_gold_pred_cols", action="store_true",
                   help="If set, use raw_en_all/norm_en_all columns from the gold workbook when present. "
                        "Default: ignore gold prediction columns and use predictions derived from --normalized_jsonl.")
    ap.add_argument("--sequence_aware", action="store_true",
                   help="Compute order-aware metrics; requires --sequence_order_confirmed.")
    ap.add_argument(
        "--sequence_order_confirmed",
        action="store_true",
        help=(
            "Confirm that gold and prediction token fields preserve annotated order and duplicates. "
            "Do not use this for sorted or set-valued token fields."
        ),
    )
    args = ap.parse_args()
    if args.prefer_gold_pred_cols:
        args.prediction_source = "gold_workbook_pred_cols"
    if args.sequence_aware and not args.sequence_order_confirmed:
        ap.error(
            "--sequence_aware requires --sequence_order_confirmed because sequence metrics are invalid "
            "for sorted/set-valued token fields"
        )

    os.makedirs(args.out_dir, exist_ok=True)

    gold_path = args.gold_jsonl or args.gold_xlsx
    gold_df, gold_sheet = load_gold_table(gold_path, args.gold_sheet)

    # Load normalized jsonl (only used to verify key alignment; we merge for completeness)
    norm_records = []
    with open(args.normalized_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                norm_records.append(json.loads(line))
    norm_df = pd.DataFrame(norm_records)

    gold_cols_set = set(gold_df.columns)
    norm_cols_set = set(norm_df.columns)
    gold_has_raw_en_all = "raw_en_all" in gold_cols_set
    gold_has_norm_en_all = "norm_en_all" in gold_cols_set
    norm_has_raw_en_all = "raw_en_all" in norm_cols_set
    norm_has_norm_en_all = "norm_en_all" in norm_cols_set

    if "audio_filepath" not in gold_df.columns:
        raise RuntimeError("Gold data missing column: audio_filepath")
    if "gold_final" not in gold_df.columns:
        raise RuntimeError("Gold data missing column: gold_final")


    # Prefer using token lists exported by the normalizer if they exist in the jsonl.
    # If the gold sheet also contains raw_en_all/norm_en_all, we'll keep both via merge suffixes.
    norm_cols = ["audio_filepath", "normalized_transcript", "raw_transcript", "english_translation", "duration"]
    for _c in ["raw_en_all", "norm_en_all"]:
        if _c in norm_df.columns and _c not in norm_cols:
            norm_cols.append(_c)

    merged = gold_df.merge(
        norm_df[norm_cols],
        on="audio_filepath",
        how="left",
        suffixes=("__gold", "__norm"),
    )

    # Verified empty-Gold rows are valid negative examples and must remain in
    # evaluation so unsupported English emissions count as false positives.
    eval_df = select_evaluable_gold(merged)
    if len(eval_df) == 0:
        raise RuntimeError("No labeled rows found: gold_final is empty for all rows.")

    raw_pred_col, norm_pred_col = resolve_prediction_columns(
        eval_df.columns,
        args.prediction_source,
        gold_has_raw_en_all,
        gold_has_norm_en_all,
        norm_has_raw_en_all,
        norm_has_norm_en_all,
    )

    # Ensure stable join keys exist even if the gold workbook is minimal.
    # Some gold sheets may not include `idx` or `audio_file` — we synthesize them.
    if "idx" not in eval_df.columns:
        eval_df.insert(0, "idx", range(len(eval_df)))
    else:
        # Preserve supplied identifiers and synthesize only missing cells.
        missing_idx = eval_df["idx"].isna() | eval_df["idx"].astype(str).str.strip().eq("")
        for ordinal, frame_index in enumerate(eval_df.index[missing_idx]):
            eval_df.at[frame_index, "idx"] = f"missing_{ordinal}"

    if "audio_file" not in eval_df.columns:
        eval_df["audio_file"] = eval_df["audio_filepath"].astype(str).apply(lambda p: os.path.basename(p))
    else:
        # Fill missing audio_file from audio_filepath.
        missing = eval_df["audio_file"].isna() | (eval_df["audio_file"].astype(str).str.strip() == "")
        if missing.any():
            eval_df.loc[missing, "audio_file"] = eval_df.loc[missing, "audio_filepath"].astype(str).apply(lambda p: os.path.basename(p))

    # Build per-row detail for raw_en_all and norm_en_all.
    rows = []
    for _, row in eval_df.iterrows():
        gold_toks = split_tokens(row["gold_final"])

        raw_pred_src = row.get(raw_pred_col, "")
        norm_pred_src = row.get(norm_pred_col, "")

        raw_pred_toks = split_tokens(raw_pred_src)
        norm_pred_toks = split_tokens(norm_pred_src)

        for mode, pred in [("raw", raw_pred_toks), ("norm", norm_pred_toks)]:
            tp, fp, fn, prec, rec, f1, exact, pred_set, gold_set = compute_row_metrics(pred, gold_toks)
            row_dict = {
                "idx": row["idx"],
                "audio_filepath": row["audio_filepath"],
                "audio_file": row["audio_file"],
                "mode": mode,
                "tp": tp, "fp": fp, "fn": fn,
                "precision": prec, "recall": rec, "f1": f1,
                "exact_match": exact,
                "pred_count": len(pred_set),
                "gold_count": len(gold_set),
                "pred_tokens": ";".join(sorted(pred_set)),
                "gold_tokens": ";".join(sorted(gold_set)),
                "fp_tokens": ";".join(sorted(pred_set - gold_set)),
                "fn_tokens": ";".join(sorted(gold_set - pred_set)),
            }
            if args.sequence_aware:
                seq_metrics = _token_sequence_metrics(pred, gold_toks)
                seq_metrics["sequence_pred_count"] = len(pred)
                seq_metrics["sequence_gold_count"] = len(gold_toks)
                row_dict.update(seq_metrics)
            rows.append(row_dict)

    detail = pd.DataFrame(rows)

    # Summaries
    detail_raw = detail[detail["mode"] == "raw"].copy()
    detail_norm = detail[detail["mode"] == "norm"].copy()

    if args.sequence_aware:
        seq_summary = {
            "validity_note": (
                "Order-aware results are valid only because the caller explicitly confirmed that "
                "the evaluated fields preserve annotated token order and duplicate occurrences."
            ),
            "raw_en_all": summarize_sequence(detail_raw),
            "norm_en_all": summarize_sequence(detail_norm),
        }

    summ_raw = summarize(detail_raw)
    summ_norm = summarize(detail_norm)
    ci_raw = bootstrap_ci(detail_raw, args.bootstrap_n, args.seed)
    ci_norm = bootstrap_ci(detail_norm, args.bootstrap_n, args.seed)

    def make_summary_row(label, summ, ci):
        return {
            "mode": label,
            "n_rows": summ["n_rows"],
            "TP": summ["TP"], "FP": summ["FP"], "FN": summ["FN"],
            "micro_precision": summ["micro_precision"],
            "micro_precision_ci_low": ci["micro_precision_ci"][0],
            "micro_precision_ci_high": ci["micro_precision_ci"][1],
            "micro_recall": summ["micro_recall"],
            "micro_recall_ci_low": ci["micro_recall_ci"][0],
            "micro_recall_ci_high": ci["micro_recall_ci"][1],
            "micro_f1": summ["micro_f1"],
            "micro_f1_ci_low": ci["micro_f1_ci"][0],
            "micro_f1_ci_high": ci["micro_f1_ci"][1],
            "exact_match_rate": summ["exact_match_rate"],
            "exact_match_ci_low": ci["exact_match_ci"][0],
            "exact_match_ci_high": ci["exact_match_ci"][1],
            "macro_precision": summ["macro_precision"],
            "macro_recall": summ["macro_recall"],
            "macro_f1": summ["macro_f1"],
            "bootstrap_n": ci["n_boot"],
            "bootstrap_seed": ci["seed"],
        }

    summary_df = pd.DataFrame([
        make_summary_row("raw_en_all", summ_raw, ci_raw),
        make_summary_row("norm_en_all", summ_norm, ci_norm),
    ])

    # Top tokens + category breakdown
    top_fp_raw = top_tokens(detail_raw, "fp_tokens", args.topn)
    top_fn_raw = top_tokens(detail_raw, "fn_tokens", args.topn)
    top_fp_norm = top_tokens(detail_norm, "fp_tokens", args.topn)
    top_fn_norm = top_tokens(detail_norm, "fn_tokens", args.topn)

    cat_raw = category_breakdown(detail_raw)
    cat_norm = category_breakdown(detail_norm)

    # Add base context columns into detailed sheets if present in gold
    base_cols = [c for c in ["idx", "audio_filepath", "audio_file",
                                 "raw_en_all", "norm_en_all",
                                 "raw_en_all__gold", "norm_en_all__gold",
                                 "raw_en_all__norm", "norm_en_all__norm",
                                 "gold_final", "hints"] if c in eval_df.columns]
    # Duration may have suffix due to merge
    if "duration__gold" in eval_df.columns:
        base_cols.insert(3, "duration__gold")
    elif "duration" in eval_df.columns:
        base_cols.insert(3, "duration")

    base = eval_df[base_cols].copy()
    if "duration__gold" in base.columns:
        base = base.rename(columns={"duration__gold": "duration"})

    detail_raw_out = detail_raw.merge(base, on=["idx", "audio_filepath", "audio_file"], how="left")
    detail_norm_out = detail_norm.merge(base, on=["idx", "audio_filepath", "audio_file"], how="left")

    # Write outputs
    out_xlsx = os.path.join(args.out_dir, f"gold_eval_{args.tag}.xlsx")
    if not args.skip_xlsx:
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
            summary_df.to_excel(writer, index=False, sheet_name="summary")
            detail_raw_out.to_excel(writer, index=False, sheet_name="detailed_raw_en_all")
            detail_norm_out.to_excel(writer, index=False, sheet_name="detailed_norm_en_all")
            top_fp_raw.to_excel(writer, index=False, sheet_name="top_fp_raw")
            top_fn_raw.to_excel(writer, index=False, sheet_name="top_fn_raw")
            top_fp_norm.to_excel(writer, index=False, sheet_name="top_fp_norm")
            top_fn_norm.to_excel(writer, index=False, sheet_name="top_fn_norm")
            cat_raw.to_excel(writer, index=False, sheet_name="error_categories_raw")
            cat_norm.to_excel(writer, index=False, sheet_name="error_categories_norm")
            if args.sequence_aware:
                pd.DataFrame([
                    {"mode": "raw_en_all", **seq_summary["raw_en_all"]},
                    {"mode": "norm_en_all", **seq_summary["norm_en_all"]},
                ]).to_excel(writer, index=False, sheet_name="sequence_aware_summary")

    # CSVs
    detail_raw_out.to_csv(os.path.join(args.out_dir, "detailed_raw_en_all.csv"), index=False)
    detail_norm_out.to_csv(os.path.join(args.out_dir, "detailed_norm_en_all.csv"), index=False)

    # JSON summary
    summary_json = {
        "raw_en_all": {**summ_raw, **ci_raw},
        "norm_en_all": {**summ_norm, **ci_norm},
        "gold_rows": int(len(eval_df)),
        "gold_file": os.path.basename(gold_path),
        "gold_format": os.path.splitext(gold_path)[1].lower().lstrip("."),
        "gold_sheet": gold_sheet,
        "normalized_jsonl": os.path.basename(args.normalized_jsonl),
        "prediction_source": args.prediction_source,
        "tokenization": {
            "delimiter_preference": [";", ",", "whitespace"],
            "token_normalization": "lowercase + strip punctuation ends + remove internal whitespace"
        }
    }
    if args.sequence_aware:
        summary_json["sequence_aware"] = seq_summary
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    print("OK")
    print(f"Rows with gold_final: {len(eval_df)}")
    if not args.skip_xlsx:
        print(f"Wrote: {out_xlsx}")
    print(f"Wrote: {os.path.join(args.out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
