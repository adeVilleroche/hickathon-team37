# Hickathon team 37

Unsupervised valence/arousal estimation for parliamentary speeches
(`assemblee`, `senat` in French; `uk_commons`, `us_congress` in English).
There are no training labels, so the pipeline builds pseudo-targets from
resources with human valence/arousal ratings (EmoBank, NRC-VAD) and submits
them directly. The leaderboard metric is Lin's concordance correlation
coefficient (CCC).

## Setup

```sh
uv sync
```

Place the competition CSVs and lexicons under `data/` (`x_train_final.csv`,
`x_test_final.csv`, `y_test_zero.csv`, `Features_dictionary_EN_FR.xlsx`,
`lexicons/NRC-VAD-Lexicon*/`). Download EmoBank once:

```sh
mkdir -p data/emobank
curl -L https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/emobank.csv \
  -o data/emobank/emobank.csv
```

## Run

```sh
uv run python run_pipeline.py --workers 8 --compare-regressor
# submission: outputs/targets_v4/submission_direct.csv
```

Each stage writes `.stage.json` with the command it ran. It is reused only
when that command and every upstream stage are unchanged; `--force <stage>`
reruns it anyway. A full run from scratch takes about 30 minutes on CPU, most
of it Word2Vec training.

| Stage | Module | Output |
|---|---|---|
| embeddings | `embeddings` | `outputs/embeddings_w2v/`: French and English Word2Vec models trained on the competition text, aligned with orthogonal Procrustes using NRC bilingual word pairs as anchors |
| emobank_proxy | `emobank_proxy` | `outputs/emobank_w2v/`: EmoBank TF-IDF and cross-lingual embedding Ridge models, plus their predictions |
| emobank_portable | `emobank_portable` | `outputs/emobank_portable/`: EmoBank models on the organizer-style NRC/context features |
| blend | `blend_targets` | `outputs/targets_v4/`: v4 targets, `submission_direct.csv`, `blend_report.json` |
| compare | `compare_regressor` | `outputs/targets_v4/regressor/comparison.json` |

Useful blend flags (`run_pipeline.py` passes them through):
- `--components`: choose which components to blend.
- `--tfidf-french`: use dictionary-translated TF-IDF on French rows.
- `--per-language`: standardise French and English separately before the final rescale.

## Method

**One English scale for both languages.** The shipped `nrc_*` and `ctx_*`
columns were computed by the organizers on an English translation
(`text_en`) of every speech, French included, using NRC-VAD v2.1.
`portable_features` reimplements those formulas from the feature dictionary
so they can also be computed on EmoBank sentences. Run it alone to check
fidelity against the shipped columns on English rows (median correlation
about 0.93):

```sh
uv run python -m hickathon_team37.portable_features
```

Some features are left out of the transfer set:
- **Length-sensitive features** (counts, min/max, quantiles): EmoBank
  sentences are much shorter than speeches.
- **Features anchored on `!`/`?`**: the French transcripts use `!` as a
  transcription convention, which made French arousal variance about 4×
  that of English.

**Blend weights fitted on human labels.**
1. Each component is affinely calibrated to the EmoBank scale on the dev
   split. The components are the NRC lexicon mean, portable Ridge, portable
   LightGBM, Word2Vec embedding Ridge, and TF-IDF Ridge.
2. Non-negative weights are fitted on EmoBank dev labels.
3. The blend is checked on EmoBank test, which nothing was fitted on.
4. The final values are rescaled to the EmoBank dev mean/std.

French rows have no TF-IDF component, so their weight is spread over the
remaining components.

| EmoBank test CCC | valence | arousal |
|---|---|---|
| v4 blend (Word2Vec) | 0.577 | 0.340 |
| v4 blend (FastText) | 0.576 | 0.330 |
| portable components only | 0.507 | 0.251 |
| best old single component (TF-IDF) | 0.49 | 0.25 |

**No regressor on top of the targets.** In the 0.55 leaderboard run, an
XGBoost model reproduced its own pseudo-target with r = 0.994 (valence) and
0.999 (arousal), so it contributed nothing. Scored on EmoBank test, a
regressor trained on the v4 targets reaches 0.507 / 0.259, below the direct
blend. The submission is therefore the direct blend.

`outputs/baseline_055/` keeps the 0.55 submission and its predictions,
read-only.

## Limitations

- EmoBank is English sentence-level text. Agreement on EmoBank test does not
  validate the French rows or speech-level aggregation.
- The organizers' tokenizer and cue lists are unpublished, so the
  recomputed features only approximate the shipped ones (see the fidelity
  report).
- The hidden target's scale is unknown. The final rescale uses EmoBank's
  dev mean/std, which CCC rewards only if the target is distributed
  similarly.
- Lexicon and EmoBank biases (genre, annotator population) carry into the
  targets.

## Competition constraints

The rules forbid pretrained models, paid tools, personal GPUs and AutoML
libraries. Everything here is trained from scratch on CPU from the provided
data, EmoBank and NRC-VAD. Leaderboard submissions are limited, so model
choices are validated offline on EmoBank.
