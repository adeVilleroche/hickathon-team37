# Hickathon team 37

## Environment and data

Install `uv`, then create the project environment:

```sh
uv sync
```

Place the provided CSVs and lexicons under `data/`, preserving the existing
directory layout. The initial pipeline supports `assemblee` and `senat`
(French), plus `uk_commons` and `us_congress` (English).

## Jupyter walkthroughs

Open these notebooks in order using the project's `.venv` Python environment:

1. [Explore the input data](./src/explore_data.ipynb)
2. [Generate lexicon pseudo-targets](./src/generate_proxy_targets.ipynb)
3. [Train, validate, and create a submission](./src/train_validate_submit.ipynb)
4. [Analyze results](./src/analyze_results.ipynb)

The analysis notebook reads a finished run (default `outputs/full_run`), prints
held-out and test-reproduction metrics, and saves figures plus `summary.json`
under `outputs/figures/<run>/`. Set `ANALYSIS_OUTPUT_DIR` to analyze another
run, or `ANALYSIS_SAMPLE_ROWS` for a quick preview.

The notebooks explain and invoke the Python modules; they do not contain a
second copy of the scoring or model implementation. Their outputs go under
`outputs/notebook_run/` to keep them separate from the standard CLI outputs.
By default, the generation and training notebooks process all rows. For a
small preview, set `PIPELINE_NOTEBOOK_MAX_ROWS` before launching Jupyter; the
training notebook also accepts `PIPELINE_NOTEBOOK_MAX_ROUNDS` and
`PIPELINE_NOTEBOOK_NTHREAD` for controlling smoke-run cost and parallelism.

## Generate pseudo-targets and a submission

Run the lexicon scorer first:

```sh
uv run python -m hickathon_team37.lexicon_targets --workers 4
```

It writes `outputs/targets/train_targets.csv` and
`outputs/targets/test_targets.csv`. Text is split into sentence chunks and
non-overlapping windows of at most 100 tokens. NRC VAD scores are normalized
to `[0, 1]`; sentence chunk scores are combined using the number of lexicon
hits as weights. Text with no matched lexicon terms receives the explicit
neutral proxy `0.5` on both axes. Alternative weighting and window summaries
are retained as model features.

Then train the regressors and write the submission:

```sh
uv run python -m hickathon_team37.train_xgb \
  --targets-dir outputs/targets --target-version v1
```

The model is trained to reproduce the generated `proxy_valence` and
`proxy_arousal` labels. Its grouped validation split holds out source/date
groups. `outputs/metrics.json` reports pseudo-label reproduction metrics;
these are **not** measures of agreement with human or gold-standard sentiment
labels. `outputs/predictions.csv` includes both the direct lexicon proxy and
the model estimates, while `outputs/submission.csv` contains the model
estimates in the required target columns.

Run the focused scorer tests with:

```sh
uv run python -m unittest discover -s tests
```

## Interpretation and limitations

There are no real chunk-level targets in this workflow. The documented
sentence-level hit-weighted lexicon aggregation defines the proxy; model
validation only checks whether a model can reproduce that rule from the
available features. It cannot establish real-world sentiment accuracy.
Lexicon coverage, negation, context, and differences between the French and
English lexicon releases remain limitations.

`x_Italia.csv` is not currently supported: it lacks the `id` and `source`
columns required by the pipeline, and an Italian lexicon/source mapping has
not been configured.

## v3 pipeline: EmoBank + cross-lingual Word2Vec

The v3 pipeline replaces the lexicon-only proxy with a blend of three signals:

1. NRC VAD lexicon targets from `hickathon_team37.lexicon_targets`.
2. An EmoBank TF-IDF + Ridge regressor (English text).
3. A cross-lingual Word2Vec + Ridge regressor. English and French Word2Vec
   spaces are trained separately and aligned with orthogonal Procrustes using
   the bilingual NRC-VAD lexicon as anchor pairs, so EmoBank labels transfer to
   French text.

EmoBank is not committed. Download the corpus once:

```sh
mkdir -p data/emobank
curl -L https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/emobank.csv \
  -o data/emobank/emobank.csv
```

`run_pipeline.py` now runs the v4 pipeline (next section). The v3 stages
can still be run individually:

Or run each stage manually:

```sh
uv run python -m hickathon_team37.embeddings --output-dir outputs/embeddings
uv run python -m hickathon_team37.emobank_proxy --output-dir outputs/emobank
uv run python -m hickathon_team37.hybrid_targets --output-dir outputs/targets_v3
uv run python -m hickathon_team37.train_xgb \
  --targets-dir outputs/targets_v3 --target-version v3 \
  --embeddings-dir outputs/embeddings \
  --calibration-json outputs/emobank/calibration.json
```

`hybrid_targets` blends calibrated lexicon, TF-IDF and cross-lingual embedding
predictions, then rescales the result to the EmoBank dev-set Valence/Arousal
mean and standard deviation. This calibration directly targets Lin's
Concordance Correlation Coefficient (CCC), which penalizes mean and variance
drift in addition to correlation. Weights are configurable
(`--weight-lexicon`, `--weight-embedding`, `--weight-tfidf`); inspect
`outputs/emobank/metrics.json` for the EmoBank dev/test CCC of each component.

`train_xgb` now reports CCC alongside RMSE/MAE/R2 and supports grouped
cross-validation (`--cv-folds`), embedding features, EmoBank component features,
and optional post-hoc CCC calibration (`--calibration-json`). `run_honest.py`
accepts the same v3 options plus `--direct-weight` to blend model predictions
with the direct calibrated proxy.

Note: `--max-rows` reads the head of each CSV. The competition CSVs are ordered
by source, so a small `--max-rows` only sees French rows. Use a mixed-source
sample or omit the flag when validating the English path.


## v4 pipeline: organizer English-space features + human-label blend weights

The competition CSVs ship NRC (`nrc_*`) and lexical-context (`ctx_*`) features
that the organizers computed on an English translation (`text_en`) of every
speech, French included, with NRC-VAD v2.1. v4 builds on that shared scale:

1. `portable_features` reimplements those two families from the feature
   dictionary so they can be computed on EmoBank sentences. Run it alone to
   check fidelity against the shipped columns on English rows
   (`outputs/portable_fidelity.csv`; median correlation about 0.93).
   Length-sensitive features and the `!`/`?`-anchored context features are
   excluded from transfer: the French transcripts use `!` as a transcription
   convention, which inflated French arousal variance about 4x.
2. `emobank_portable` trains Ridge and LightGBM on EmoBank with those features
   and applies them to every competition row through the shipped columns.
3. `blend_targets` calibrates each component (lexicon mean, portable models,
   word2vec embedding model, TF-IDF model) to the EmoBank scale on dev, fits
   non-negative blend weights on EmoBank dev human labels, reports EmoBank
   test CCC, and rescales to the EmoBank dev mean/std. French rows skip the
   dictionary-translated TF-IDF unless `--tfidf-french` is given.
4. `compare_regressor` checks whether a regressor trained on the
   pseudo-targets adds anything, scored on EmoBank test human labels.

```sh
uv run python run_pipeline.py --workers 8 --compare-regressor
# -> outputs/targets_v4/submission_direct.csv
```

Each stage records its command in `.stage.json` and reruns only when that
command or an upstream stage changes (`--force <stage>` to rerun anyway).
The 0.55 leaderboard submission and its predictions are kept read-only in
`outputs/baseline_055/`; the `outputs/targets_v3`, `outputs/emobank` and
`outputs/embeddings` directories were regenerated with FastText afterwards and
no longer correspond to it.

Regressor finding: in the 0.55 run the XGBoost model reproduced its own
pseudo-target with r = 0.994 (valence) and 0.999 (arousal), and on EmoBank
test a student regressor scores within about 0.005 CCC of the direct blend.
The submission is therefore the direct blend; the BiGRU was removed.
