# Hickathon team 37

Unsupervised valence/arousal estimation for parliamentary speeches
(`assemblee`, `senat` in French; `uk_commons`, `us_congress` in English).
There are no training labels, so every model is fitted on resources with
**human** ratings (EmoBank, ParlaSent, NRC-VAD) and applied to the speeches.
The leaderboard metric is Lin's concordance correlation coefficient (CCC).

**Final submission (v8): CCC 0.57 valence, 0.51 arousal.**

## Reports

- Part 1 scientific paper (2 pages): `reports/part1/report_part1.pdf`
- Part 2 White Book (1 page): `reports/part2/whitebook.pdf`

`make -C reports assets` regenerates their numbers and figures from the
pipeline outputs, and `make -C reports` builds both PDFs. The build fails if
either exceeds its page limit.

## Setup

```sh
uv sync
```

Inputs, all under `data/` (`run_pipeline.py` checks them first and names any missing file):

| Path | Source |
|---|---|
| `x_train_final.csv`, `x_test_final.csv`, `y_test_zero.csv` | competition |
| `lexicons/NRC-VAD-Lexicon-v2.1/`, `lexicons/NRC-VAD-Lexicon/` | competition (NRC-VAD v2.1 and the multilingual v1 lexicon) |
| `emobank/emobank.csv` | [EmoBank](https://github.com/JULIELab/EmoBank) (Buechel & Hahn 2017), see below |
| `parlasent/ParlaSent_EN.jsonl`, `parlasent/ParlaSent_EN_test.jsonl` | [ParlaSent](https://huggingface.co/datasets/classla/ParlaSent) (Mochtak, Rupnik & Ljubešić 2023, CC-BY-SA-4.0) |

```sh
mkdir -p data/emobank
curl -L https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/emobank.csv -o data/emobank/emobank.csv
```

## Run

```sh
uv run python run_pipeline.py --n-rows 10000   # demo: first 2,500 rows of each source (10,000), about 2 minutes
uv run python run_pipeline.py --workers 8      # full data (about 40 minutes on 16 CPU cores)
uv run python -m unittest discover tests       # unit tests
```

### Inference from the checkpoint (no training)

```sh
uv run python predict.py                               # df = pd.read_csv('data/x_test_final.csv', nrows=10000)
uv run python predict.py --csv data/x_train_final.csv  # same on the train file
```

`predict.py` loads the models that the full run saved in `outputs/full` (Word2Vec,
alignment, EmoBank Ridge models, portable models, blend weights) and scores the
first 10,000 rows in about 10 seconds. The output is `outputs/inference/predictions.csv`.
Both axes use the blend, which is exactly the submitted arousal. The ParlaSent valence
stack and the French TF-IDF bridge were not saved, so valence is the blend's (v6) and
French rows go without the TF-IDF component. See `src/hickathon_team37/inference.py`.

`notebooks/demo.ipynb` runs the same 10,000-row demo one stage per cell, with an
explanation and the key numbers of each stage.

- **Outputs.** A run writes into `outputs/full/<stage>/`, or
  `outputs/sample_<n>/<stage>/` for a sample run, so a demo never overwrites a
  full run. The submission is `<run>/submission/submission.csv`.
- **Sampling.** `--n-rows N` takes the first `N/4` rows of each source from
  each split, in file order. The CSVs are sorted by source, so the first `N` rows
  would all be French.
- **Caching.** A stage is skipped when its `.stage.json` marker matches the
  configuration and no upstream stage reran. `--force STAGE ...` reruns stages
  and everything downstream of them.
- **Reproducibility.** Word2Vec is bit-reproducible only with `--workers 1` and
  a fixed `PYTHONHASHSEED` (gensim seeds its vectors with Python's `hash`).
  Every other stage is deterministic.

## Code layout

```
run_pipeline.py                  command line: builds a PipelineConfig, runs the pipeline
src/hickathon_team37/
  config.py                      PipelineConfig: data/output paths, sample size, seed, workers
  data.py                        loading competition CSVs, EmoBank, ParlaSent, NRC dictionary; sampling
  text.py                        tokenising, sentence splitting, word-weighted aggregation per speech
  metrics.py                     CCC, affine calibration, rescaling to a reference mean/std
  pipeline.py                    the stages, their dependencies and the cache
  submission.py                  final file: v8 valence + blend arousal
  features/
    portable.py                  the organizers' NRC/context features, recomputed on any English text
    lexicon.py                   native-language, negation-aware sentence lexicon
    punctuation.py               punctuation cues and their mapping between corpora
  models/
    embeddings.py                Word2Vec per language, Procrustes alignment, SIF sentence vectors
    emobank_proxy.py             EmoBank TF-IDF / embedding Ridge on whole speeches
    tfidf_bridge.py              TF-IDF component for French via translation-side features
    portable_models.py           EmoBank Ridge / LightGBM on the portable features
    chunk_scores.py              EmoBank proxy models per sentence
    blend.py                     NNLS blend fitted on EmoBank dev (the submitted arousal)
    teacher.py                   stacked EmoBank teacher per sentence
    v3_recipe.py                 the hand-weighted v3 valence recipe
    parlasent.py                 valence stack weighted on ParlaSent labels (the submitted valence)
notebooks/demo.ipynb             step-by-step 10,000-row demo
notebooks/explore_data.ipynb     data exploration
tests/                           unit tests
```

| Stage | Reads from | Main output |
|---|---|---|
| `sample` | (sample runs only) | first rows of each source of `x_train_final.csv`, `x_test_final.csv`, `y_test_zero.csv` |
| `embeddings` | sample | `w2v_{fr,en}.model`, `procrustes.npz`, speech vectors |
| `emobank_proxy` | embeddings | EmoBank models, `calibration.json`, `{train,test}_pred.csv` |
| `tfidf_bridge` | emobank_proxy | `test_pred.csv`: French TF-IDF via the translation |
| `portable_models` | sample | `fidelity.csv`, models, `{train,test}_pred.csv` |
| `sentence_lexicon` | sample | `sentence_lexicon_test.csv` |
| `chunk_scores` | embeddings, emobank_proxy | `test_pred.csv`: sentence-level EmoBank scores |
| `blend` | portable_models, emobank_proxy, chunk_scores, tfidf_bridge | `test_targets.csv`, `blend_report.json` |
| `teacher` | embeddings, emobank_proxy | `test_targets.csv`, `teacher.joblib`, `teacher_report.json` |
| `parlasent` | embeddings, emobank_proxy, portable_models, sentence_lexicon, blend, teacher | `test_targets.csv`, `parlasent_report.json` |
| `submission` | parlasent, blend | `submission.csv`, `final_report.json` |

## Method

**Arousal: EmoBank blend, scored per sentence (`blend`).**
- **Components.** Five per axis:
  - the NRC lexicon mean;
  - a Ridge and a LightGBM on the portable features (`portable_models`);
  - an embedding Ridge and a TF-IDF Ridge (`emobank_proxy`), applied sentence
    by sentence and word-weighted per speech (`chunk_scores`), because the
    target is a "chunks weighted mean" and EmoBank items are sentences.
- **Calibration.** Each component is affinely calibrated on EmoBank dev.
- **Weights.** Non-negative weights are fitted on EmoBank dev labels and checked
  on EmoBank test.
- **Scale.** The result is rescaled to the EmoBank dev mean/std.

**Valence: a stack weighted on parliamentary labels (`parlasent`).** EmoBank
misjudged valence weighting for this domain: it gave the lexicon zero weight,
yet the lexicon-heavy v3 won on the leaderboard. ParlaSent's human sentiment
labels on UK Parliament sentences (6 classes mapped to 0..5) are used instead
to weight three components:
1. **The v3 recipe** (`v3_recipe`): hand-set weights over
   - the native-language sentence lexicon,
   - the embedding model,
   - the TF-IDF model.
2. **The EmoBank teacher** (`teacher`): word+char TF-IDF, SIF embeddings, and
   LightGBM on portable features plus punctuation cues, stacked on 5-fold
   out-of-fold predictions. EmoBank test CCC is 0.617 / 0.471, against 0.579 /
   0.337 for the blend.
3. **An in-domain TF-IDF Ridge** trained on ParlaSent sentences.

Every component is scored on ParlaSent sentences exactly as on speeches. The
weights are non-negative.
- **Held-out check.** Fitted on the ParlaSent training pool and scored on its
  random test file, the stack reaches r = 0.586. The v3 recipe alone gets
  0.540, the teacher 0.549.

**Reaching French text.** The training corpora are English. French speeches get
the same models in three ways:
- **Aligned Word2Vec spaces.** One model per language is trained on the
  speeches, and the English space is rotated onto the French one with
  orthogonal Procrustes over NRC translation pairs.
- **Word-by-word NRC translation**, for the TF-IDF models.
- **Translation-side organizer features.** The `nrc_*` and `ctx_*` columns were
  computed by the organizers on an English translation of every speech.
  `features.portable` reimplements those formulas (median r about 0.93 with the
  shipped columns), so EmoBank models read them for both languages.
  `tfidf_bridge` and the ParlaSent in-domain model also reach French speeches
  through a LightGBM bridge from these features, trained on English speeches. On
  held-out English groups the bridge reaches r = 0.82 (valence) and 0.71
  (arousal).

Two kinds of features are left out of the transfer:
- **Length-sensitive features** (counts, min/max, quantiles): EmoBank sentences
  are much shorter than speeches.
- **Features anchored on "!"/"?"**: French transcripts use "!" as a
  transcription convention. The teacher instead maps punctuation cues onto
  EmoBank's distribution within each source.

## Version history

The code for earlier versions remains in git history (before the restructuring commit).

| Version | Idea | Valence | Arousal |
|---|---|---|---|
| v3 | hand-weighted sentence lexicon + EmoBank models | 0.55 | 0.35 |
| v4 | NNLS blend fitted on EmoBank dev, TF-IDF bridge for French | 0.50 | 0.48 |
| v6 | valence: average of v3 and the blend; EmoBank models scored per sentence | 0.56 | 0.51 |
| v7 | stacked EmoBank teacher (arousal submitted only) | – | 0.48 |
| **v8** | **valence stack weighted on ParlaSent; v6 arousal** | **0.57** | **0.51** |

A regressor trained on the pseudo-targets was tried and dropped: it reproduced
its own target (r = 0.994) and scored below the direct blend on EmoBank test.

**Where every number comes from.** No weight or scale is fitted to leaderboard scores:
- the output mean/std come from EmoBank dev labels;
- the v3 weights were hand-set before any leaderboard feedback;
- blend weights are fitted on EmoBank dev, and stack weights on ParlaSent labels.

Leaderboard scores were used only to choose between whole versions.

## Limitations

- **English-only validation.** EmoBank and ParlaSent are English sentence-level
  text. Agreement on them does not validate the French rows or speech-level
  aggregation.
- **Approximate features.** The organizers' tokenizer and cue lists are
  unpublished, so the recomputed features only approximate the shipped ones.
- **Unknown target scale.** The final rescale uses EmoBank's dev mean/std,
  which CCC rewards only if the hidden target is distributed similarly.
- **Inherited biases.** Lexicon, EmoBank and ParlaSent biases (genre, annotator
  population) carry into the predictions.

## Competition constraints

The rules forbid pretrained models, paid tools, personal GPUs and AutoML
libraries. Everything here is trained from scratch on CPU, from the provided
data, EmoBank, ParlaSent and NRC-VAD.
