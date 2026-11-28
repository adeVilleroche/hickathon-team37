from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hickathon_team37.embeddings import embed_documents, load_split
from hickathon_team37.lexicon_targets import SOURCE_LANGUAGE
from hickathon_team37.metrics import (
    apply_affine,
    ccc,
    fit_affine_calibration,
    regression_metrics,
)

AXES = (("valence", "V"), ("arousal", "A"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train EmoBank regressors (TF-IDF and cross-lingual Word2Vec) and "
            "generate Valence/Arousal pseudo-targets for the competition data."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--emobank-path", type=Path, default=Path("data/emobank/emobank.csv")
    )
    parser.add_argument(
        "--embeddings-dir", type=Path, default=Path("outputs/embeddings")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/emobank"))
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--max-features", type=int, default=100000)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args()


def load_emobank(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing EmoBank corpus: {path}")
    frame = pd.read_csv(path)
    required = {"split", "V", "A", "text"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"EmoBank is missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=["split", "V", "A", "text"]).reset_index(drop=True)
    frame["valence"] = (frame["V"].astype(float) - 1.0) / 4.0
    frame["arousal"] = (frame["A"].astype(float) - 1.0) / 4.0
    frame["text"] = frame["text"].astype(str)
    return frame


def load_aligned_models(
    embeddings_dir: Path,
) -> tuple[Word2Vec, Word2Vec, np.ndarray, int]:
    french = Word2Vec.load(str(embeddings_dir / "w2v_fr.model"))
    english = Word2Vec.load(str(embeddings_dir / "w2v_en.model"))
    with np.load(embeddings_dir / "procrustes.npz") as archive:
        rotation = archive["rotation"]
    return french, english, rotation, int(rotation.shape[0])


def build_tfidf_model(
    train_texts: pd.Series,
    train_labels: np.ndarray,
    args: argparse.Namespace,
) -> Pipeline:
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=args.min_df,
                    max_features=args.max_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            ("ridge", Ridge(alpha=args.ridge_alpha)),
        ]
    )
    pipeline.fit(train_texts, train_labels)
    return pipeline


def build_embedding_model(
    embeddings: np.ndarray,
    labels: np.ndarray,
    args: argparse.Namespace,
) -> Pipeline:
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=args.ridge_alpha)),
        ]
    )
    pipeline.fit(embeddings, labels)
    return pipeline


def evaluate(
    prediction: np.ndarray,
    actual: np.ndarray,
    calibration: tuple[float, float],
) -> dict[str, object]:
    slope, intercept = calibration
    calibrated = apply_affine(prediction, slope, intercept)
    return {
        "n": len(actual),
        "raw": regression_metrics(prediction, actual),
        "calibrated": regression_metrics(calibrated, actual),
    }


def predict_competition(
    frame: pd.DataFrame,
    french: Word2Vec,
    english: Word2Vec,
    rotation: np.ndarray,
    dim: int,
    embedding_models: dict[str, Pipeline],
    tfidf_models: dict[str, Pipeline],
    precomputed_embeddings: np.ndarray | None = None,
) -> pd.DataFrame:
    result = pd.DataFrame({"id": frame["id"].to_numpy()})
    language = frame["source"].map(SOURCE_LANGUAGE)
    if precomputed_embeddings is not None:
        embeddings = precomputed_embeddings
    else:
        embeddings = np.zeros((len(frame), dim), dtype=np.float32)
        for code, model in (("fr", french), ("en", english)):
            mask = (language == code).to_numpy()
            if not mask.any():
                continue
            embeddings[mask] = embed_documents(
                frame.loc[mask, "clean_text"],
                model,
                rotation if code == "en" else None,
                dim,
            )
    for axis, _ in AXES:
        result[f"emo_emb_{axis}"] = embedding_models[axis].predict(embeddings)

    english_mask = (language == "en").to_numpy()
    for axis, _ in AXES:
        values = np.full(len(frame), np.nan, dtype=np.float64)
        if english_mask.any():
            values[english_mask] = tfidf_models[axis].predict(
                frame.loc[english_mask, "clean_text"]
            )
        result[f"emo_tfidf_{axis}"] = values
    return result


def load_precomputed_embeddings(
    embeddings_dir: Path, split: str, frame: pd.DataFrame
) -> np.ndarray | None:
    embedding_path = embeddings_dir / f"{split}_emb_full.npy"
    id_path = embeddings_dir / f"{split}_ids.npy"
    if not embedding_path.exists() or not id_path.exists():
        return None
    embeddings = np.load(embedding_path)
    ids = np.load(id_path)
    if embeddings.shape[0] != len(frame) or not np.array_equal(
        ids, frame["id"].to_numpy()
    ):
        return None
    return embeddings


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    emobank = load_emobank(args.emobank_path)
    french, english, rotation, dim = load_aligned_models(args.embeddings_dir)

    train = emobank[emobank["split"] == "train"]
    dev = emobank[emobank["split"] == "dev"]
    test = emobank[emobank["split"] == "test"]
    if train.empty or dev.empty:
        raise ValueError("EmoBank needs non-empty train and dev splits")

    train_embeddings = embed_documents(
        train["text"], english, rotation, dim
    ).astype(np.float64)
    dev_embeddings = embed_documents(dev["text"], english, rotation, dim).astype(
        np.float64
    )
    test_embeddings = embed_documents(
        test["text"], english, rotation, dim
    ).astype(np.float64)

    embedding_models: dict[str, Pipeline] = {}
    tfidf_models: dict[str, Pipeline] = {}
    calibration: dict[str, dict[str, dict[str, float]]] = {}
    reference: dict[str, dict[str, float]] = {}
    report: dict[str, object] = {}

    for axis, source_column in AXES:
        train_labels = train[axis].to_numpy(dtype=np.float64)
        dev_labels = dev[axis].to_numpy(dtype=np.float64)
        test_labels = test[axis].to_numpy(dtype=np.float64)

        embedding_models[axis] = build_embedding_model(
            train_embeddings, train_labels, args
        )
        tfidf_models[axis] = build_tfidf_model(train["text"], train_labels, args)

        dev_embedding = embedding_models[axis].predict(dev_embeddings)
        test_embedding = embedding_models[axis].predict(test_embeddings)
        dev_tfidf = tfidf_models[axis].predict(dev["text"])
        test_tfidf = tfidf_models[axis].predict(test["text"])

        embedding_calibration = fit_affine_calibration(dev_embedding, dev_labels)
        tfidf_calibration = fit_affine_calibration(dev_tfidf, dev_labels)
        calibration[axis] = {
            "embedding": {
                "slope": embedding_calibration[0],
                "intercept": embedding_calibration[1],
            },
            "tfidf": {
                "slope": tfidf_calibration[0],
                "intercept": tfidf_calibration[1],
            },
        }
        reference[axis] = {
            "mean": float(dev_labels.mean()),
            "std": float(dev_labels.std()),
            "train_mean": float(train_labels.mean()),
            "train_std": float(train_labels.std()),
        }
        report[axis] = {
            "embedding": {
                "dev": evaluate(dev_embedding, dev_labels, embedding_calibration),
                "test": evaluate(test_embedding, test_labels, embedding_calibration),
            },
            "tfidf": {
                "dev": evaluate(dev_tfidf, dev_labels, tfidf_calibration),
                "test": evaluate(test_tfidf, test_labels, tfidf_calibration),
            },
        }
        print(
            f"{axis}: emb dev ccc={ccc(apply_affine(dev_embedding, *embedding_calibration), dev_labels):.4f} "
            f"tfidf dev ccc={ccc(apply_affine(dev_tfidf, *tfidf_calibration), dev_labels):.4f}",
            flush=True,
        )

    for axis, _ in AXES:
        joblib.dump(
            embedding_models[axis], args.output_dir / f"embedding_{axis}.joblib"
        )
        joblib.dump(tfidf_models[axis], args.output_dir / f"tfidf_{axis}.joblib")

    with (args.output_dir / "calibration.json").open("w", encoding="utf-8") as handle:
        json.dump({"calibration": calibration, "reference": reference}, handle, indent=2)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    for split, name in (("train", "x_train_final.csv"), ("test", "x_test_final.csv")):
        frame = load_split(args.data_dir, name, args.max_rows)
        precomputed = load_precomputed_embeddings(
            args.embeddings_dir, split, frame
        )
        predictions = predict_competition(
            frame,
            french,
            english,
            rotation,
            dim,
            embedding_models,
            tfidf_models,
            precomputed,
        )
        for axis, _ in AXES:
            slope = calibration[axis]["embedding"]["slope"]
            intercept = calibration[axis]["embedding"]["intercept"]
            predictions[f"emo_emb_{axis}_cal"] = apply_affine(
                predictions[f"emo_emb_{axis}"].to_numpy(), slope, intercept
            )
            tfidf_slope = calibration[axis]["tfidf"]["slope"]
            tfidf_intercept = calibration[axis]["tfidf"]["intercept"]
            raw_tfidf = predictions[f"emo_tfidf_{axis}"].to_numpy(dtype=np.float64)
            calibrated_tfidf = np.full_like(raw_tfidf, np.nan)
            valid = np.isfinite(raw_tfidf)
            calibrated_tfidf[valid] = apply_affine(
                raw_tfidf[valid], tfidf_slope, tfidf_intercept
            )
            predictions[f"emo_tfidf_{axis}_cal"] = calibrated_tfidf
        predictions["source"] = frame["source"].to_numpy()
        predictions.to_csv(args.output_dir / f"{split}_pred.csv", index=False)
        print(f"Wrote {split}_pred.csv rows={len(predictions)}", flush=True)


if __name__ == "__main__":
    main()
