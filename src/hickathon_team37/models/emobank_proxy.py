"""EmoBank TF-IDF and embedding Ridge models, applied to whole speeches.

EmoBank (Buechel & Hahn 2017) gives about 10k English sentences human
valence/arousal ratings, rescaled here to 0..1. Two Ridge models per axis are
fitted on its train split:
- ``tfidf``: word 1-2-gram TF-IDF. French speeches are translated word by word
  through the bilingual NRC dictionary before scoring.
- ``embedding``: mean Word2Vec vector in the French-aligned space, so French
  speeches are read natively.

The EmoBank dev split fixes each model's affine calibration and the reference
mean/std (``calibration.json``) that later stages rescale to.

Stage ``emobank_proxy`` writes the models, ``calibration.json``, ``metrics.json``,
``emobank_components.csv`` (dev/test predictions with labels, used to fit the
blend) and ``{train,test}_pred.csv`` (speech-level predictions, raw and calibrated).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hickathon_team37.config import PipelineConfig
from hickathon_team37.data import AXES, SOURCE_LANGUAGE, build_french_to_english, load_emobank, load_texts
from hickathon_team37.metrics import apply_affine, ccc, fit_affine_calibration, regression_metrics
from hickathon_team37.models.embeddings import AlignedEmbeddings
from hickathon_team37.text import translate_tokens

RIDGE_ALPHA = 1.0
TFIDF_MAX_FEATURES = 100_000
TFIDF_MIN_DF = 3


def build_tfidf_model(texts: pd.Series, labels: np.ndarray) -> Pipeline:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=TFIDF_MIN_DF,
        max_features=TFIDF_MAX_FEATURES,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )
    return Pipeline([("tfidf", vectorizer), ("ridge", Ridge(alpha=RIDGE_ALPHA))]).fit(texts, labels)


def build_embedding_model(embeddings: np.ndarray, labels: np.ndarray, alpha: float = RIDGE_ALPHA) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))]).fit(embeddings, labels)


def evaluate(prediction: np.ndarray, actual: np.ndarray, calibration: tuple[float, float]) -> dict[str, object]:
    calibrated = apply_affine(prediction, *calibration)
    return {"n": len(actual), "raw": regression_metrics(prediction, actual), "calibrated": regression_metrics(calibrated, actual)}


@dataclass
class EmoBankProxy:
    """The fitted embedding and TF-IDF Ridge models, one per axis."""

    embedding_models: dict[str, Pipeline]
    tfidf_models: dict[str, Pipeline]

    @classmethod
    def load(cls, directory: Path) -> "EmoBankProxy":
        return cls(
            {axis: joblib.load(directory / f"embedding_{axis}.joblib") for axis in AXES},
            {axis: joblib.load(directory / f"tfidf_{axis}.joblib") for axis in AXES},
        )

    def save(self, directory: Path) -> None:
        for axis in AXES:
            joblib.dump(self.embedding_models[axis], directory / f"embedding_{axis}.joblib")
            joblib.dump(self.tfidf_models[axis], directory / f"tfidf_{axis}.joblib")

    def predict(
        self,
        frame: pd.DataFrame,
        embeddings: AlignedEmbeddings,
        french_to_english: dict[str, str],
        precomputed: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Raw ``emo_emb_{axis}`` and ``emo_tfidf_{axis}`` for every row (``id``, ``source``, ``clean_text``)."""
        result = pd.DataFrame({"id": frame["id"].to_numpy()})
        vectors = precomputed if precomputed is not None else embeddings.embed_frame(frame)
        for axis in AXES:
            result[f"emo_emb_{axis}"] = self.embedding_models[axis].predict(vectors)

        language = frame["source"].map(SOURCE_LANGUAGE)
        english_mask = (language == "en").to_numpy()
        french_mask = (language == "fr").to_numpy()
        for axis in AXES:
            values = np.full(len(frame), np.nan, dtype=np.float64)
            if english_mask.any():
                values[english_mask] = self.tfidf_models[axis].predict(frame.loc[english_mask, "clean_text"])
            if french_mask.any() and french_to_english:
                translated = frame.loc[french_mask, "clean_text"].map(lambda text: translate_tokens(text, french_to_english))
                values[french_mask] = self.tfidf_models[axis].predict(translated)
            result[f"emo_tfidf_{axis}"] = values
        return result


def load_precomputed_embeddings(embeddings_dir: Path, split: str, frame: pd.DataFrame) -> np.ndarray | None:
    """Speech vectors saved by the ``embeddings`` stage, if they cover exactly ``frame``'s rows."""
    embedding_path = embeddings_dir / f"{split}_emb_full.npy"
    id_path = embeddings_dir / f"{split}_ids.npy"
    if not embedding_path.exists() or not id_path.exists():
        return None
    vectors = np.load(embedding_path)
    ids = np.load(id_path)
    if vectors.shape[0] != len(frame) or not np.array_equal(ids, frame["id"].to_numpy()):
        return None
    return vectors


def run(cfg: PipelineConfig) -> None:
    """Stage ``emobank_proxy``: fit on EmoBank, calibrate on dev, predict every speech."""
    output_dir = cfg.stage_dir("emobank_proxy")
    embeddings_dir = cfg.stage_dir("embeddings")
    embeddings = AlignedEmbeddings.load(embeddings_dir)
    emobank = load_emobank(cfg.emobank_path)
    splits = {name: emobank[emobank["split"] == name] for name in ("train", "dev", "test")}
    vectors = {name: embeddings.embed_english(frame["text"]).astype(np.float64) for name, frame in splits.items()}

    proxy = EmoBankProxy({}, {})
    calibration: dict[str, dict[str, dict[str, float]]] = {}
    reference: dict[str, dict[str, float]] = {}
    report: dict[str, object] = {}
    held_out = pd.concat([splits["dev"], splits["test"]])
    components = held_out[["id", "split", "valence", "arousal"]].reset_index(drop=True)
    for axis in AXES:
        labels = {name: frame[axis].to_numpy(dtype=np.float64) for name, frame in splits.items()}
        proxy.embedding_models[axis] = build_embedding_model(vectors["train"], labels["train"])
        proxy.tfidf_models[axis] = build_tfidf_model(splits["train"]["text"], labels["train"])
        predictions = {
            "embedding": {name: proxy.embedding_models[axis].predict(vectors[name]) for name in ("dev", "test")},
            "tfidf": {name: proxy.tfidf_models[axis].predict(splits[name]["text"]) for name in ("dev", "test")},
        }
        calibration[axis], report[axis] = {}, {}
        for model, pred in predictions.items():
            components[f"{model}_{axis}"] = np.concatenate([pred["dev"], pred["test"]])
            slope, intercept = fit_affine_calibration(pred["dev"], labels["dev"])
            calibration[axis][model] = {"slope": slope, "intercept": intercept}
            report[axis][model] = {name: evaluate(pred[name], labels[name], (slope, intercept)) for name in ("dev", "test")}
        reference[axis] = {
            "mean": float(labels["dev"].mean()),
            "std": float(labels["dev"].std()),
            "train_mean": float(labels["train"].mean()),
            "train_std": float(labels["train"].std()),
        }
        print(
            f"  {axis}: EmoBank dev CCC embedding={report[axis]['embedding']['dev']['calibrated']['ccc']:.4f} "
            f"tfidf={report[axis]['tfidf']['dev']['calibrated']['ccc']:.4f}",
            flush=True,
        )

    proxy.save(output_dir)
    components.to_csv(output_dir / "emobank_components.csv", index=False)
    (output_dir / "calibration.json").write_text(
        json.dumps({"calibration": calibration, "reference": reference}, indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    french_to_english = build_french_to_english(cfg.lexicon_dir)
    for split in ("train", "test"):
        frame = load_texts(cfg, split)
        predictions = proxy.predict(frame, embeddings, french_to_english, load_precomputed_embeddings(embeddings_dir, split, frame))
        for axis in AXES:
            for model, column in (("embedding", f"emo_emb_{axis}"), ("tfidf", f"emo_tfidf_{axis}")):
                raw = predictions[column].to_numpy(dtype=np.float64)
                calibrated = np.full_like(raw, np.nan)
                valid = np.isfinite(raw)
                calibrated[valid] = apply_affine(raw[valid], calibration[axis][model]["slope"], calibration[axis][model]["intercept"])
                predictions[f"{column}_cal"] = calibrated
        predictions["source"] = frame["source"].to_numpy()
        predictions.to_csv(output_dir / f"{split}_pred.csv", index=False)
        print(f"  wrote {split}_pred.csv rows={len(predictions)}", flush=True)
