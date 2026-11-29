"""Give French speeches a TF-IDF component through the organizers' translation.

The EmoBank TF-IDF model reads English only, but the CSVs ship features that
the organizers computed on an English translation (``text_en``) of every
speech: NRC statistics (``nrc_*``), mean GloVe vectors (``glove_mean_*``),
English cue densities (``en_*``) and lexical-context features (``ctx_*``).

LightGBM learns, on English train speeches, to predict their raw TF-IDF score
from those translation-side features. It is validated on held-out English
source/date groups and then predicts every test speech. Features anchored on
"!" or "?" are excluded: French transcripts use them as transcription
conventions (see ``features.portable.PUNCTUATION_ANCHORED``).

Stage ``tfidf_bridge`` writes ``test_pred.csv`` (``tfidf_bridge_{axis}``, plus
``bridge_trained_on`` marking speeches the model was fitted on) and
``metrics.json`` (held-out English fit). The English test speeches it never saw
let the blend rehearse the French situation (``blend.english_rehearsal``).
"""

from __future__ import annotations

import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from hickathon_team37.config import PipelineConfig
from hickathon_team37.data import AXES, SOURCE_LANGUAGE, competition_columns, load_columns
from hickathon_team37.metrics import ccc

TRANSLATION_PREFIXES = ("nrc_", "glove_mean_", "en_", "ctx_")
PUNCTUATION_MARKERS = ("exclamation", "question")
MAX_ENGLISH_ROWS = 400_000  # English train speeches used to fit (sampled if more)
VALIDATION_FRACTION = 0.1  # share of source/date groups held out for early stopping
LGBM_THREADS = 12
LGBM_PARAMS = {
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}


def translation_features(columns: list[str]) -> list[str]:
    """Organizer columns computed on the English translation, minus "!"/"?"-anchored ones."""
    return [
        column
        for column in columns
        if column.startswith(TRANSLATION_PREFIXES) and not any(marker in column for marker in PUNCTUATION_MARKERS)
    ]


def load_split(cfg: PipelineConfig, split: str, features: list[str]) -> pd.DataFrame:
    """Translation-side features of a split, joined with its speech-level EmoBank TF-IDF prediction."""
    frame = load_columns(cfg, split, ["id", "source", "date", *features], dtype={column: np.float32 for column in features})
    tfidf = pd.read_csv(
        cfg.stage_dir("emobank_proxy") / f"{split}_pred.csv", usecols=["id", *(f"emo_tfidf_{axis}" for axis in AXES)]
    )
    return frame.merge(tfidf, on="id", how="left", validate="one_to_one")


def group_holdout(frame: pd.DataFrame, fraction: float, seed: int) -> np.ndarray:
    """Mask of rows whose (source, date) group is held out, so validation never shares a sitting with training."""
    groups = (frame["source"].astype(str) + "_" + frame["date"].astype(str)).to_numpy()
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    held_out = rng.choice(unique, size=max(1, int(len(unique) * fraction)), replace=False)
    return np.isin(groups, held_out)


def run(cfg: PipelineConfig) -> None:
    """Stage ``tfidf_bridge``."""
    output_dir = cfg.stage_dir("tfidf_bridge")
    features = translation_features(competition_columns(cfg, "train"))
    print(f"  bridge features={len(features)}", flush=True)
    train = load_split(cfg, "train", features)
    test = load_split(cfg, "test", features)

    english = train[train["source"].map(SOURCE_LANGUAGE).to_numpy() == "en"].reset_index(drop=True)
    if len(english) > MAX_ENGLISH_ROWS:
        english = english.sample(n=MAX_ENGLISH_ROWS, random_state=cfg.seed).reset_index(drop=True)
    held_out = group_holdout(english, VALIDATION_FRACTION, cfg.seed)
    trained_ids = set(english.loc[~held_out, "id"])

    test_french = test["source"].map(SOURCE_LANGUAGE).to_numpy() == "fr"
    output = pd.DataFrame({"id": test["id"], "source": test["source"], "bridge_trained_on": test["id"].isin(trained_ids).to_numpy()})
    metrics: dict[str, object] = {"features": features, "english_rows": int(len(english)), "axes": {}}
    for axis in AXES:
        target = f"emo_tfidf_{axis}"
        X = english[features].to_numpy(dtype=np.float32)
        y = english[target].to_numpy(dtype=np.float64)
        model = lgb.LGBMRegressor(**LGBM_PARAMS, n_jobs=LGBM_THREADS, random_state=cfg.seed, verbose=-1)
        with warnings.catch_warnings():  # newer LightGBM renames eval_set; same behaviour
            warnings.filterwarnings("ignore", message=".*eval_set.*")
            model.fit(
                X[~held_out],
                y[~held_out],
                eval_set=[(X[held_out], y[held_out])],
                callbacks=[lgb.early_stopping(100, verbose=False)],
            )
        validation, actual = model.predict(X[held_out]), y[held_out]
        values = model.predict(test[features].to_numpy(dtype=np.float32))
        output[f"tfidf_bridge_{axis}"] = values
        english_tfidf = test.loc[~test_french, target]
        metrics["axes"][axis] = {
            "holdout_r": float(np.corrcoef(validation, actual)[0, 1]),
            "holdout_r2": float(1 - np.mean((validation - actual) ** 2) / actual.var()),
            "holdout_ccc": ccc(validation, actual),
            "best_iteration": int(model.best_iteration_),
            "test_distribution": {
                "french_bridge_mean": float(values[test_french].mean()),
                "french_bridge_std": float(values[test_french].std()),
                "english_tfidf_mean": float(english_tfidf.mean()),
                "english_tfidf_std": float(english_tfidf.std()),
            },
        }
        print(f"  {axis}: held-out English r={metrics['axes'][axis]['holdout_r']:.4f}", flush=True)

    output.to_csv(output_dir / "test_pred.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
