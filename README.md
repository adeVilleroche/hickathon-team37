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
uv run python run_pipeline.py --workers 8              # v5: outputs/final/submission.csv
uv run python run_pipeline.py --workers 8 --chunked    # also v6: outputs/final_v6/submission.csv
```

Each stage writes `.stage.json` with the command it ran. It is reused only
when that command and every upstream stage are unchanged; `--force <stage>`
reruns it anyway. A full run from scratch takes about 30 minutes on CPU, most
of it Word2Vec training.

| Stage | Module | Output |
|---|---|---|
| embeddings | `embeddings` | `outputs/embeddings_w2v/`: French and English Word2Vec models trained on the competition text, aligned with orthogonal Procrustes using NRC bilingual word pairs as anchors |
| emobank_proxy | `emobank_proxy` | `outputs/emobank_w2v/`: EmoBank TF-IDF and cross-lingual embedding Ridge models, plus their predictions |
| tfidf_bridge | `tfidf_bridge` | `outputs/tfidf_bridge/`: TF-IDF predictions for French rows, from a model trained on English rows |
| emobank_portable | `emobank_portable` | `outputs/emobank_portable/`: EmoBank models on the organizer-style NRC/context features |
| blend | `blend_targets` | `outputs/targets_v4/`: v4 targets, `submission_direct.csv`, `blend_report.json` |
| compare | `compare_regressor` | `outputs/targets_v4/regressor/comparison.json` (with `--compare-regressor`) |
| sentence_lexicon | `sentence_lexicon` | `outputs/components/sentence_lexicon_test.csv`: native-language, negation-aware sentence lexicon scores |
| final | `final_submission` | `outputs/final/submission.csv`: the v5 submission |
| chunk_scores | `chunk_scores` | `outputs/chunk_scores/test_pred.csv`: EmoBank models applied per sentence (with `--chunked`) |
| blend_v6 / final_v6 | `blend_targets`, `final_submission` | `outputs/targets_v6/`, `outputs/final_v6/submission.csv` (with `--chunked`) |

Useful blend flags (`run_pipeline.py` passes them through):
- `--components`: choose which components to blend.
- `--tfidf-french`: use dictionary-translated TF-IDF on French rows instead of the bridge.
- `--no-tfidf-bridge`: French rows skip TF-IDF entirely, as before the bridge.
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

**French TF-IDF through the translation.** The TF-IDF model reads only
English, but it is the largest blend component (weight 0.33 for valence,
0.21 for arousal). `tfidf_bridge` trains LightGBM on English rows to predict
their TF-IDF score from the translation-side organizer features (`nrc_*`,
`glove_mean_*`, `en_*`, `ctx_*`; "!"/"?" features excluded), then predicts
the French rows. On held-out English source/date groups it reaches r = 0.82
(valence) and 0.71 (arousal).

The blend also replays the French case on English rows the bridge never
trained on (`english_rehearsal` in `blend_report.json`). Compared with the
blend that uses the real TF-IDF:
- with the bridge, r = 0.93 (valence) and 0.92 (arousal);
- with no TF-IDF, r = 0.85 and 0.87.

It also narrows the English–French arousal gap on test from about 0.042
to 0.029.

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

## Final submission (v5) and chunk-level scoring (v6)

Leaderboard comparison of whole pipeline versions showed they are
complementary:

| Version | Valence | Arousal |
|---|---|---|
| v3 | 0.55 | 0.35 |
| v4 | 0.50 | 0.48 |

v3 wins valence through its native French, negation-aware sentence lexicon;
v4 wins arousal through its EmoBank TF-IDF and embedding models.

`final_submission` therefore builds v5 as follows:
- **Valence:** an equal-weight average of the standardised v3 recipe
  (`v3_recipe`, rebuilt from the pipeline: r = 0.94 with the original 0.55
  file) and the v4 blend.
- **Arousal:** v4 alone.
- **Scale:** both axes are rescaled to the EmoBank dev mean/std.

The 0.5 share is an a-priori equal weight, never tuned on scores.

v6 (`--chunked`) is the same combination built on a v4 blend whose EmoBank
embedding and TF-IDF scores are computed per sentence and averaged per
speech, weighted by word count (`chunk_scores`). The target is named "chunks
weighted mean", while EmoBank models are trained on single sentences. Since
EmoBank items are single sentences, chunk-level and speech-level scoring are
identical there, so v6 can only be judged on the leaderboard: keep it per
axis only if it beats v5.

**v7 (`--teacher-v7`, `emobank_teacher`)** replaces the v4 blend with a
stronger EmoBank teacher, scored per sentence:
- **Components:** a word+char TF-IDF Ridge on punctuation-free text, a Ridge
  on SIF-weighted word2vec vectors, and LightGBM on the portable features plus
  punctuation cues.
- **Stacking:** the three are combined by a Ridge fitted on 5-fold
  out-of-fold predictions over EmoBank train+dev.
- **EmoBank test CCC:** 0.617 / 0.471, against 0.579 / 0.337 for the v4
  blend.
- **Punctuation on competition text:** each cue is replaced by its
  within-source percentile, mapped onto EmoBank's distribution. Raw "!"
  density is 10× EmoBank's in French transcripts and zero in US Congress
  text.

**v8 (`--parlasent-v8`, `parlasent_valence`)** changes valence only;
arousal stays v6's.
- **Labels:** ParlaSent (Mochtak, Rupnik & Ljubešić 2023,
  [classla/ParlaSent](https://huggingface.co/datasets/classla/ParlaSent),
  CC-BY-SA-4.0) gives UK Parliament sentences 6-level human sentiment
  labels, mapped to a 0–5 ordinal scale. Download `ParlaSent_EN.jsonl` and
  `ParlaSent_EN_test.jsonl` into `data/parlasent/`.
- **Stack:** valence is a non-negative stack of the v3 recipe, the v7
  teacher and a TF-IDF Ridge trained on ParlaSent sentences. Its weights are
  fitted on the ParlaSent labels.
- **French:** the in-domain TF-IDF reaches French through a bridge from the
  translation-side organizer features.
- **Held-out check:** fitted on the training pool and scored on the 2,600
  randomly sampled test sentences, r = 0.586. The v3 recipe alone gets 0.540,
  the v7 teacher 0.549, and v6's valence 0.539.
- **Agreement with the leaderboard:** ParlaSent ranks the versions the same
  way the leaderboard did (v3 > v4, v6 ≈ v3).

**Where every number comes from.** No weight or scale in the pipeline is
derived from leaderboard scores:
- the output mean/std come from EmoBank dev labels, the calibration fixed
  since v3;
- the v3 weights were hand-set in v3;
- the v4/v6 weights are NNLS fits on EmoBank dev;
- the valence share is fixed at 0.5.

Leaderboard scores are used only to choose between whole versions.

Two diagnostic probes were submitted to estimate the target's mean and std
from leaderboard scores (see `SUBMISSIONS.md`). We then judged that fitting
anything that way is probably against Art. 7 bis (v), so their files and
tooling were removed, and nothing in the pipeline uses their results.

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
