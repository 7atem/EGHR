---
title: EGHR English Word Recovery
emoji: 🔤
colorFrom: yellow
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Recover English words written in Arabic script by ASR
---

# EGHR demo

This is a web demo of **EGHR** (Evidence-Grounded English Word Recovery). Paste an Arabic-script ASR transcript and the English translation of the same audio. The demo shows how each EGHR variant restores the English words it can match phonetically, along with the evidence for every edit.

Paper: H. O. Ismail, M. M. Ramadan, and S. Heshmat, "EGHR: Evidence-Grounded English Word Recovery in Arabic-English Code-Switched ASR," *IEEE Access*, 2026.

## Run locally

From the repository root:

```bash
pip install -e ".[demo]"
python demo/app.py
```

## Deploy as a Hugging Face Space

1. Create a new **Gradio** Space.
2. Copy `app.py`, `requirements.txt` and this `README.md` into the Space. Keep the YAML header: it is the Space configuration.
3. `requirements.txt` already installs EGHR from this repository (github.com/7atem/EGHR).

The free CPU tier is enough. EGHR-Safe downloads CAMeLBERT-DA (about 0.4 GB) on first use.
