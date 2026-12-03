# EGHR: Evidence-Grounded English Word Recovery

**Recover English words that Arabic speech recognizers write in Arabic script, using local, auditable edits.**

[![Open the demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/7atem/EGHR/blob/main/demo/EGHR_demo.ipynb)

Arabic-dominant ASR systems such as Whisper keep the *sound* of English words in code-switched speech but write them in Arabic letters. For example, *application* comes out as `الابليكيشن`. The word can then no longer be found by search, and one term appears under many spellings. EGHR fixes this after recognition, without retraining the recognizer and without letting a generative model rewrite the transcript.

> H. O. Ismail, M. M. Ramadan, and S. Heshmat, "EGHR: Evidence-Grounded English Word Recovery in Arabic-English Code-Switched ASR," *IEEE Access*, 2026. [doi:10.1109/ACCESS.2026.3759335](https://doi.org/10.1109/ACCESS.2026.3759335)

<p align="center"><img src="docs/method_one_word.png" width="900" alt="EGHR on one word: the translation proposes 'application', generated Arabic spellings are matched to the raw transcript on consonants, and the span is replaced while the article ال is kept"></p>

## How it works: the translation proposes, the transcript authorizes

Whisper produces two outputs from the same audio:
- a **raw transcript** in Arabic script, which keeps the Arabic but writes English words in Arabic letters;
- an **English translation**, which has the English words in Latin script but also translates all the Arabic.

EGHR combines the two outputs:

1. Every English word in the translation is a **proposal**.
2. EGHR spells each proposal in Arabic script in the ways a speaker might pronounce it.
3. A proposal is **accepted only if a span of the raw transcript matches it phonetically.** The match is made on consonant skeletons, with vetoes, a threshold and a runner-up margin.
4. Only the matched span changes. Arabic clitics such as the article ال are set aside and reattached.

Every edit is tied to a candidate, a span and a score, so its behaviour can be inspected. A translated word with no matching sound in the transcript changes nothing.

## Results

All results below come from the article, with the system frozen before held-out testing. "Code-switched segments" are the segments whose reference contains both languages.

| Held-out data (EGHR-Safe) | Raw Whisper | EGHR-Safe |
|---|---|---|
| ArzEn: English-term F1, 6 unseen speakers, all improve | 0.443 | **0.630** |
| ArzEn: code-switched segments | 0.214 | **0.512** |
| Mixat: English-term F1, 4 held-out episodes, all improve | 0.469 | **0.583** |
| Mixat: code-switched segments | 0.091 | **0.493** |
| ZAEBUC-Spoken: English-term F1 | 0.536 | **0.549** |

- **Precision:** EGHR-Safe makes 49% fewer new false additions than EGHR-Full.
- **Speed:** it averages 0.19 s of post-processing per segment on one CPU thread.
- **WER:** it lowers word error rate on all three corpora.

On technical lectures (Docker-300), EGHR-Full raises English-term F1 from 0.488 to **0.857**. As the figure shows, the three EGHR variants are the only methods with precision above 0.88 and recall above 0.80 together. The alternatives compared include glossary prompting, cross-script matching, neural transliteration and local LLMs.

<p align="center"><img src="docs/precision_recall.jpg" width="660" alt="Precision and recall on Docker-300: the three EGHR variants are alone in the upper-right corner"></p>

## Install

```bash
pip install "eghr[safe] @ git+https://github.com/7atem/EGHR.git"   # EGHR-Safe with CAMeLBERT (recommended)
pip install "eghr @ git+https://github.com/7atem/EGHR.git"         # Lean and Full only (no PyTorch)
```

Python 3.10 or later. EGHR-Safe downloads the CAMeLBERT-DA model, about 0.4 GB, from Hugging Face the first time it runs.

## Quick start

```python
from eghr import recover

r = recover(
    raw="هنعمل ديبلوي للابليكيشن على السيرفر",                     # Whisper transcript (task=transcribe)
    translation="We will deploy the application on the server.",  # Whisper translation (task=translate)
    variant="safe",
)
r.text          # 'هنعمل deploy لل application على ال server'
r.added_terms   # ['application', 'deploy', 'server']
r.edits         # [{'english': 'deploy', 'source': 'ديبلوي', 'score': 1.025, ...}, ...]
```

For many segments, load the engine once:

```python
from eghr import Recoverer

eghr = Recoverer("safe")                                  # or "full", "lean"
results = eghr.batch([(raw, translation) for raw, translation in segments])
```

From the command line:

```bash
eghr --raw "افتح التيرمينال واكتب الباسورد" --translation "Open the terminal and type the password."
eghr --input examples/segments.jsonl --output recovered.jsonl --variant safe
```

Each JSONL line needs `raw_transcript` and `english_translation`. The output adds `eghr_text`, `eghr_added_terms` and `eghr_edits`.

### Getting the two inputs from Whisper

```python
import whisper
model = whisper.load_model("large-v3")
raw = model.transcribe("clip.wav", language="ar", task="transcribe")["text"]
translation = model.transcribe("clip.wav", language="ar", task="translate")["text"]
```

## Choosing a variant

| Variant | Use it for | Extra dependencies | Time per segment* |
|---|---|---|---|
| **EGHR-Safe** | Conversational, mostly Arabic speech, where false additions matter | PyTorch, CAMeLBERT-DA | 0.19 s |
| **EGHR-Full** | Dense technical speech, offline, when recall matters most | none | 7.52 s |
| **EGHR-Lean** | The core method with no language-model or lexicon dependencies | none | 1.43 s |

\*Measured on Docker-300 lecture segments with one CPU thread, excluding recognition.

`Recoverer("safe", use_camelbert=False)` runs EGHR-Safe without PyTorch. Its results then differ slightly from the published configuration.

## Evaluation

`eghr.metrics` implements the article's primary metric, **English-term F1**. For each segment it compares the set of distinct English words in the reference with the set of distinct Latin-script words in the output, then averages over segments. A word written in Arabic script does not count.

```python
from eghr.metrics import term_f1
mean_f1, per_segment = term_f1(system_outputs, reference_transcripts)
```

## Reproducibility

- **Frozen engines.** The engines and resources in this repository are byte-identical to the files frozen before held-out evaluation. `tests/test_frozen.py` checks their SHA-256 values, including the engine prefix `84d5432c` and the EGHR-Safe specification prefix `ec0da35a` cited in the article (`frozen/`).
- **Same outputs as the paper.** The public API reproduces the published held-out predictions exactly. This was verified on a seeded sample of 1,080 segments: 120 per corpus for each variant on ArzEn, Mixat and ZAEBUC-Spoken, all identical.
- **Run the tests** with `pip install -e ".[safe,test]" && pytest`.
- **Replay package.** The text-level replay package, with saved recognizer outputs, predictions, references, audits and every script behind the article's numbers, is on Zenodo: [10.5281/zenodo.24379376](https://doi.org/10.5281/zenodo.24379376). It includes reference transcripts of ArzEn, Mixat and ZAEBUC-Spoken that remain under their providers' terms, so access is granted on request.

## Demo

[![Open the demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/7atem/EGHR/blob/main/demo/EGHR_demo.ipynb)

`demo/` contains a Gradio app: paste a transcript and its translation, and see each EGHR variant's edits side by side. To try it without installing anything, open the notebook in Colab and choose *Runtime → Run all*; the last cell prints a public link to the app. To run it locally: `pip install -e ".[demo]" && python demo/app.py`.

## Citation

```bibtex
@article{ismail2026eghr,
  author  = {Ismail, Hatem Osama and Ramadan, Mountasser Mohamed and Heshmat, Samia},
  title   = {{EGHR}: Evidence-Grounded English Word Recovery in {Arabic-English} Code-Switched {ASR}},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3759335}
}
```

## License

The code is released under the MIT License. The bundled resource files (CMU Pronouncing Dictionary, a CALIMA-GLF word-form lexicon and wordfreq frequencies) keep their own licenses; see [NOTICE.md](NOTICE.md). No speech-corpus data are included.

Electrical Engineering Department, Faculty of Engineering, Aswan University, Egypt.
