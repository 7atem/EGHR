"""EGHR web demo (Gradio). Run locally with `python demo/app.py`; also runs in Colab (demo/EGHR_demo.ipynb)."""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src" / "eghr").is_dir():  # running from a repository checkout
    sys.path.insert(0, str(ROOT / "src"))

import gradio as gr

from eghr import Recoverer

TITLE = "EGHR: Evidence-Grounded English Word Recovery"
INTRO = """
Arabic speech recognizers often write English words in Arabic script (*application* → `الابليكيشن`).
**EGHR** fixes this after recognition: the recognizer's English **translation proposes** candidates, and only a
phonetically matching span of the **raw transcript authorizes** an edit. Arabic words and clitics are left in place.

Paste a Whisper transcript (`task=transcribe`) and its translation (`task=translate`) of the same clip, or try an example.
Paper: *EGHR: Evidence-Grounded English Word Recovery in Arabic-English Code-Switched ASR*, IEEE Access, 2026.
"""
EXAMPLES = [
    ["هنعمل ديبلوي للابليكيشن على السيرفر", "We will deploy the application on the server."],
    ["افتح التيرمينال واكتب الباسورد", "Open the terminal and type the password."],
    ["الكونتينر بيشتغل جوه الدوكر", "The container runs inside Docker."],
    ["ونوع معين من الابليكيشن", "one operating system and a specific type of application"],
    ["انا رحت الدورة امبارح", "I went to the course yesterday."],
]
LABELS = {"safe": "EGHR-Safe (precision, conversational speech)",
          "full": "EGHR-Full (recall, technical speech)",
          "lean": "EGHR-Lean (core method)"}
_ENGINES: dict = {}
LATIN = re.compile(r"[A-Za-z][A-Za-z0-9'+.#-]*")


def engine(variant: str) -> Recoverer:
    if variant not in _ENGINES:
        _ENGINES[variant] = Recoverer(variant)
    return _ENGINES[variant]


def render(text: str, added: list[str]) -> str:
    added_set = {a.lower() for a in added}

    def mark(m: re.Match) -> str:
        w = m.group(0)
        cls = "new" if w.lower().strip(".'") in added_set else "old"
        return f'<span class="{cls}">{html.escape(w)}</span>'

    body = LATIN.sub(mark, html.escape(text))
    return f'<div class="eghr" dir="rtl">{body}</div>'


def run(raw: str, translation: str, variants: list[str]):
    raw, translation = (raw or "").strip(), (translation or "").strip()
    if not raw:
        return "<p>Enter a raw transcript.</p>", []
    blocks, rows = [], []
    for key in ("safe", "full", "lean"):
        if LABELS[key] not in variants:
            continue
        r = engine(key)(raw, translation)
        note = "no change" if r.text == raw else "recovered: " + ", ".join(r.added_terms or ["(none)"])
        blocks.append(f"<h4>{LABELS[key]}</h4>{render(r.text, r.added_terms)}<p class='note'>{html.escape(note)}</p>")
        for e in r.edits:
            rows.append([LABELS[key].split(" ")[0], e.get("source", ""), e.get("english", ""),
                         " ".join(e.get("prefixes") or []), round(float(e.get("score", 0)), 3),
                         "checked" if e.get("camel") else ""])
    blocks.insert(0, f"<h4>Raw transcript</h4>{render(raw, [])}")
    return "".join(blocks), rows


CSS = """
.eghr {font-size: 1.35em; line-height: 2; padding: 6px 12px; border-radius: 8px; background: var(--block-background-fill);}
.eghr .new {background: #ffe08a; color: #222; padding: 1px 4px; border-radius: 4px; font-weight: 600;}
.eghr .old {background: #d7e9ff; color: #222; padding: 1px 4px; border-radius: 4px;}
.note {color: var(--body-text-color-subdued); margin-top: 2px;}
"""

# Gradio 6 takes css in launch(); Gradio 4-5 take it in Blocks().
_V6 = int(gr.__version__.split(".")[0]) >= 6
LAUNCH_KW = {"css": CSS} if _V6 else {}

with gr.Blocks(title=TITLE, **({} if _V6 else {"css": CSS})) as demo:
    gr.Markdown(f"# {TITLE}\n{INTRO}")
    with gr.Row():
        raw_in = gr.Textbox(label="Raw transcript (Arabic script)", lines=3, rtl=True)
        tr_in = gr.Textbox(label="English translation of the same audio", lines=3)
    variants = gr.CheckboxGroup(list(LABELS.values()), value=list(LABELS.values()), label="Variants")
    go = gr.Button("Recover English words", variant="primary")
    out_html = gr.HTML()
    ledger = gr.Dataframe(headers=["Variant", "Raw span", "English", "Clitic kept", "Score", "CAMeLBERT"],
                          label="EGHR-Safe edit ledger: every edit with its evidence", wrap=True)
    gr.Examples(EXAMPLES, [raw_in, tr_in])
    gr.Markdown("Yellow: English word recovered by EGHR. Blue: Latin-script word already in the transcript. "
                "EGHR-Safe loads CAMeLBERT-DA on first use, which takes about a minute.")
    go.click(run, [raw_in, tr_in, variants], [out_html, ledger])

if __name__ == "__main__":
    demo.launch(**LAUNCH_KW)
