# Third-party data and models

The EGHR source code is MIT-licensed (`LICENSE`). The bundled resource files below are
derived from third-party data and remain under the original licenses.

| File | Contents | Source and license |
|---|---|---|
| `src/eghr/resources/cmudict.dict` | English pronunciations (used by EGHR-Safe) | The CMU Pronouncing Dictionary, Carnegie Mellon University. BSD-style license: <https://github.com/cmusphinx/cmudict/blob/master/LICENSE> |
| `src/eghr/resources/ARABIC_MORPH_LEXICON.json` → `functional_forms`, `verb_forms`, `nominal_forms` | Inflected Arabic word forms (EGHR-Safe lexicon check) | Compiled from the CALIMA-GLF morphological database (`calima-glf-01`) distributed with CAMeL Tools; S. Khalifa, S. Hassan, and N. Habash, "A morphological analyzer for Gulf Arabic verbs," *Proc. WANLP*, 2017. CC BY 4.0. |
| `src/eghr/resources/ARABIC_MORPH_LEXICON.json` → `wordfreq_ar` | Arabic word frequencies (Zipf scale) | wordfreq by Robyn Speer, <https://github.com/rspeer/wordfreq>. Data under CC BY-SA 4.0; this subset is shared under the same license. |
| `src/eghr/resources/kept_arabic_canon_minimum.json` | Protected Arabic word list (EGHR-Lean/Full) | Authors' own; CC BY 4.0. |

EGHR-Safe also downloads **CAMeLBERT-DA** (`CAMeL-Lab/bert-base-arabic-camelbert-da`,
revision `231698eab9ebf0ae7b518a64277b81b2fe829f2d`) from Hugging Face at run time. It is
not redistributed here; see its model card for terms. G. Inoue *et al.*, "The interplay of
variant, size, and task type in Arabic pre-trained language models," *Proc. WANLP*, 2021.

No speech-corpus data are included in this repository. The evaluation references of
ArzEn, Mixat and ZAEBUC-Spoken remain under their providers' terms. The text-level replay
package of the article is available on request through Zenodo:
<https://doi.org/10.5281/zenodo.24379376>.
