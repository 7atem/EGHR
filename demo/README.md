# EGHR demo

This is a web demo of **EGHR** (Evidence-Grounded English Word Recovery). Paste an Arabic-script ASR transcript and the English translation of the same audio. The demo shows how each EGHR variant restores the English words it can match phonetically, along with the evidence for every edit.

Paper: H. O. Ismail, M. M. Ramadan, and S. Heshmat, "EGHR: Evidence-Grounded English Word Recovery in Arabic-English Code-Switched ASR," *IEEE Access*, 2026.

## Run locally

From the repository root:

```bash
pip install -e ".[demo]"
python demo/app.py
```

## Run in Colab (free, nothing to install)

[![Open the demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/7atem/EGHR/blob/main/demo/EGHR_demo.ipynb)

Choose *Runtime → Run all*. Installing takes about a minute; the last cell prints a public `gradio.live` link and shows the app. EGHR-Safe downloads CAMeLBERT-DA (about 0.4 GB) the first time it is used.
