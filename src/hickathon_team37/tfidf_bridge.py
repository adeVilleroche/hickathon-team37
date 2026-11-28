"""Give French rows a TF-IDF component through the organizers' translation.

The EmoBank TF-IDF model only reads English text, so French speeches have no
TF-IDF prediction. The competition CSVs, however, ship features that the
organizers computed on an English translation (``text_en``) of every speech:
NRC statistics (``nrc_*``), mean GloVe vectors (``glove_mean_*``), English cue
densities (``en_*``) and lexical-context features (``ctx_*``).

This stage trains LightGBM on English rows to predict their raw TF-IDF score
from those translation-side features, validates on held-out English
source/date groups, and predicts the French rows. Features anchored on ``!`` or
``?`` are excluded: French transcripts use them as transcription conventions
(see ``portable_features.PUNCTUATION_ANCHORED``).

Outputs (``--output-dir``): ``{train,test}_pred.csv`` with
``tfidf_bridge_{axis}`` for every row and ``bridge_trained_on`` marking the
English rows the model was fitted on. English rows it never saw let
``blend_targets`` rehearse the French situation (see ``english_rehearsal``).
``metrics.json`` holds the held-out English fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from hickathon_team37.embeddings import SOURCE_LANGUAGE
from hickathon_team37.metrics import ccc

AXES = ("valence", "arousal")
TRANSLATION_PREFIXES = ("nrc_", "glove_mean_", "en_", "ctx_")
PUNCTUATION_MARKERS = ("exclamation", "question")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--emobank-dir", type=Path, default=Path("outputs/emobank_w2v"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tfidf_bridge"))
    parser.add_argument("--sample-rows", type=int, default=400_000)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--max-rounds", type=int, default=2000)
    parser.add_argument("--nthread", type=int, default=12)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def translation_features(columns: list[str]) -> list[str]:
    return [
        column
        for column in columns
        if column.startswith(TRANSLATION_PREFIXES)
        and not any(marker in column for marker in PUNCTUATION_MARKERS)
    ]


def load(args: argparse.Namespace, split: str, features: list[str]) -> pd.DataFrame:
    name = "x_train_final.csv" if split == "train" else "x_test_final.csv"
    frame = pd.read_csv(
        args.data_dir / name,
        usecols=["id", "source", "date", *features],
        dtype={column: np.float32 for column in features},
        nrows=args.max_rows,
    )
    tfidf = pd.read_csv(args.emobank_dir / f"{split}_pred.csv", usecols=["id", *(f"emo_tfidf_{axis}" for axis in AXES)])
    return frame.merge(tfidf, on="id", how="left", validate="one_to_one")


def group_holdout(frame: pd.DataFrame, fraction: float, seed: int) -> np.ndarray:
    groups = (frame["source"].astype(str) + "_" + frame["date"].astype(str)).to_numpy()
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    held_out = rng.choice(unique, size=max(1, int(len(unique) * fraction)), replace=False)
    return np.isin(groups, held_out)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    header = pd.read_csv(args.data_dir / "x_train_final.csv", nrows=0).columns.tolist()
    features = translation_features(header)
    print(f"bridge features={len(features)}", flush=True)

    train = load(args, "train", features)
    test = load(args, "test", features)
    language = {split: frame["source"].map(SOURCE_LANGUAGE).to_numpy() for split, frame in (("train", train), ("test", test))}

    english = train[language["train"] == "en"].reset_index(drop=True)
    if args.sample_rows and len(english) > args.sample_rows:
        english = english.sample(n=args.sample_rows, random_state=args.seed).reset_index(drop=True)
    held_out = group_holdout(english, args.val_fraction, args.seed)
    trained_ids = set(english.loc[~held_out, "id"])

    outputs = {
        split: pd.DataFrame(
            {"id": frame["id"], "source": frame["source"], "bridge_trained_on": frame["id"].isin(trained_ids).to_numpy()}
        )
        for split, frame in (("train", train), ("test", test))
    }
    metrics: dict[str, object] = {"features": features, "english_rows": int(len(english)), "axes": {}}
    for axis in AXES:
        target = f"emo_tfidf_{axis}"
        X = english[features].to_numpy(dtype=np.float32)
        y = english[target].to_numpy(dtype=np.float64)
        model = lgb.LGBMRegressor(
            n_estimators=args.max_rounds,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=args.nthread,
            random_state=args.seed,
            verbose=-1,
        )
        model.fit(
            X[~held_out],
            y[~held_out],
            eval_set=[(X[held_out], y[held_out])],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        validation = model.predict(X[held_out])
        actual = y[held_out]
        axis_metrics = {
            "holdout_r": float(np.corrcoef(validation, actual)[0, 1]),
            "holdout_r2": float(1 - np.mean((validation - actual) ** 2) / actual.var()),
            "holdout_ccc": ccc(validation, actual),
            "best_iteration": int(model.best_iteration_),
        }
        for split, frame in (("train", train), ("test", test)):
            french = language[split] == "fr"
            values = model.predict(frame[features].to_numpy(dtype=np.float32))
            outputs[split][f"tfidf_bridge_{axis}"] = values
            if split == "test":
                english_tfidf = frame.loc[~french, target]
                axis_metrics["test_distribution"] = {
                    "french_bridge_mean": float(values[french].mean()),
                    "french_bridge_std": float(values[french].std()),
                    "english_tfidf_mean": float(english_tfidf.mean()),
                    "english_tfidf_std": float(english_tfidf.std()),
                }
        metrics["axes"][axis] = axis_metrics
        print(f"{axis}: {json.dumps(axis_metrics)}", flush=True)

    for split, output in outputs.items():
        output.to_csv(args.output_dir / f"{split}_pred.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
