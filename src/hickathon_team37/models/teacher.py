"""A stacked EmoBank model ("teacher"), applied sentence by sentence (v7).

Three components per axis are fitted on EmoBank train+dev. Their 5-fold
out-of-fold predictions feed a Ridge meta-model, so the stack weights are
learned on human labels. EmoBank test checks the result (CCC 0.617 valence,
0.471 arousal, against 0.579 / 0.337 for the blend):

- ``tfidf``: word 1-2-gram and character 2-5-gram TF-IDF Ridge on text with
  "!", "?" and ellipses removed. Characters would otherwise carry each corpus's
  punctuation habits into the model.
- ``sif``: Ridge on SIF-weighted Word2Vec sentence vectors in the French-aligned
  space, so French sentences use the same model.
- ``portable_punct``: LightGBM on the portable NRC/context features plus
  punctuation cues, mapped onto EmoBank's distribution (``features.punctuation``).

On the test speeches, each sentence is scored as follows:
- English sentences use their own recomputed portable features;
- French sentences use their speech's shipped organizer features (computed on
  the English translation) and dictionary-translated text for TF-IDF.

Sentence scores are word-weighted per speech. The teacher's valence is one of the
three components of the v8 valence stack (``models.parlasent``).

Stage ``teacher`` writes ``test_targets.csv`` (``proxy_{axis}_v4_raw``/``proxy_{axis}_v4``),
``teacher_report.json`` and ``teacher.joblib`` (the fitted teacher, reused by ``parlasent``).
"""

from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from hickathon_team37.config import PipelineConfig
from hickathon_team37.data import AXES, SOURCE_LANGUAGE, build_french_to_english, load_columns, load_emobank
from hickathon_team37.features import portable as pf
from hickathon_team37.features.punctuation import map_columns_to_reference, punctuation_frame, strip_punctuation
from hickathon_team37.metrics import apply_affine, calibrate_to_reference, ccc, fit_affine_calibration
from hickathon_team37.models.embeddings import AlignedEmbeddings, SifEmbedder
from hickathon_team37.text import explode_sentences, translate_tokens, weighted_by_row

COMPONENTS = ("tfidf", "sif", "portable_punct")
N_FOLDS = 5
BATCH_SENTENCES = 200_000  # bounds memory on the full test split


def new_vectorizers() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    chars = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=60_000, sublinear_tf=True, strip_accents="unicode", dtype=np.float32
    )
    return words, chars


def new_lgbm(seed: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1,
    )


class Teacher:
    """Three EmoBank components per axis, stacked by a Ridge fitted on out-of-fold predictions.

    Inputs everywhere are parallel: ``texts``, ``portable`` (transfer features),
    ``punct`` (punctuation cues on EmoBank's scale) and ``embeddings`` (SIF vectors).
    """

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.models: dict[str, dict[str, object]] = {}
        self.meta: dict[str, Ridge] = {}
        self.calibration: dict[str, tuple[float, float]] = {}
        self.punct_reference: np.ndarray | None = None  # EmoBank's punctuation cues, the mapping target

    def component_inputs(self, texts: list[str], portable: np.ndarray, punct: np.ndarray, embeddings: np.ndarray, fit: bool = False):
        cleaned = strip_punctuation(texts)
        if fit:
            self.vectorizers = new_vectorizers()
            X_tfidf = sparse.hstack([v.fit_transform(cleaned) for v in self.vectorizers]).tocsr()
            self.scaler = StandardScaler().fit(embeddings)
        else:
            X_tfidf = sparse.hstack([v.transform(cleaned) for v in self.vectorizers]).tocsr()
        return {"tfidf": X_tfidf, "sif": self.scaler.transform(embeddings), "portable_punct": np.hstack([portable, punct])}

    def new_model(self, name: str):
        return Ridge(alpha=3.0) if name == "tfidf" else Ridge(alpha=1.0) if name == "sif" else new_lgbm(self.seed)

    def fit(self, texts: list[str], portable: np.ndarray, punct: np.ndarray, embeddings: np.ndarray, labels: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
        self.punct_reference = punct
        inputs = self.component_inputs(texts, portable, punct, embeddings, fit=True)
        folds = list(KFold(N_FOLDS, shuffle=True, random_state=self.seed).split(texts))
        report = {}
        for axis in AXES:
            y = labels[axis]
            oof = np.zeros((len(y), len(COMPONENTS)))
            for column, name in enumerate(COMPONENTS):
                for train_index, valid_index in folds:
                    model = self.new_model(name)
                    model.fit(inputs[name][train_index], y[train_index])
                    oof[valid_index, column] = model.predict(inputs[name][valid_index])
            self.models[axis] = {name: self.new_model(name).fit(inputs[name], y) for name in COMPONENTS}
            self.meta[axis] = Ridge(alpha=1e-3).fit(oof, y)
            stacked = self.meta[axis].predict(oof)
            self.calibration[axis] = fit_affine_calibration(stacked, y)
            report[axis] = {
                "oof_ccc": ccc(apply_affine(stacked, *self.calibration[axis], clip=False), y),
                "meta_weights": dict(zip(COMPONENTS, map(float, self.meta[axis].coef_))),
            }
        return report

    def predict(self, texts: list[str], portable: np.ndarray, punct: np.ndarray, embeddings: np.ndarray) -> dict[str, np.ndarray]:
        inputs = self.component_inputs(texts, portable, punct, embeddings)
        output = {}
        for axis in AXES:
            stacked = np.column_stack([self.models[axis][name].predict(inputs[name]) for name in COMPONENTS])
            output[axis] = apply_affine(self.meta[axis].predict(stacked), *self.calibration[axis], clip=False)
        return output


def emobank_inputs(frame: pd.DataFrame, embedder: SifEmbedder) -> tuple:
    """Teacher inputs for EmoBank sentences (English, so features are recomputed)."""
    texts = frame["text"].tolist()
    return (
        texts,
        pf.compute_frame(frame["text"])[pf.TRANSFER_COLUMNS].to_numpy(dtype=np.float64),
        punctuation_frame(texts).to_numpy(),
        embedder.embed(texts, "en"),
    )


def score_sentences(
    teacher: Teacher, sentences: pd.DataFrame, speeches: pd.DataFrame, embedder: SifEmbedder, french_to_english: dict[str, str]
) -> dict[str, np.ndarray]:
    """Teacher scores of every sentence (``explode_sentences`` output) of ``speeches``."""
    language = sentences["source"].map(SOURCE_LANGUAGE).to_numpy()
    raw_punct = punctuation_frame(sentences["clean_text"].tolist()).to_numpy()
    punct = map_columns_to_reference(raw_punct, sentences["source"].to_numpy(), teacher.punct_reference)
    organizer = speeches[pf.TRANSFER_COLUMNS].to_numpy(dtype=np.float64)
    scores = {axis: np.empty(len(sentences)) for axis in AXES}
    for start in range(0, len(sentences), BATCH_SENTENCES):
        stop = min(start + BATCH_SENTENCES, len(sentences))
        batch = sentences.iloc[start:stop]
        texts = batch["clean_text"].tolist()
        batch_language = language[start:stop]
        portable = np.empty((len(batch), len(pf.TRANSFER_COLUMNS)))
        embeddings = np.empty((len(batch), embedder.models["en"][0].vector_size))
        model_texts = list(texts)
        for code in ("en", "fr"):
            mask = batch_language == code
            if not mask.any():
                continue
            subset = [texts[i] for i in np.flatnonzero(mask)]
            embeddings[mask] = embedder.embed(subset, code)
            if code == "en":
                portable[mask] = pf.compute_frame(pd.Series(subset))[pf.TRANSFER_COLUMNS].to_numpy(dtype=np.float64)
            else:
                # French: the speech's organizer features (computed on its English translation).
                portable[mask] = organizer[batch["row"].to_numpy()[mask]]
                for i, text in zip(np.flatnonzero(mask), subset):
                    model_texts[i] = translate_tokens(text, french_to_english)
        predicted = teacher.predict(model_texts, portable, punct[start:stop], embeddings)
        for axis in AXES:
            scores[axis][start:stop] = predicted[axis]
        print(f"  scored {stop}/{len(sentences)} sentences", flush=True)
    return scores


def run(cfg: PipelineConfig) -> None:
    """Stage ``teacher``: fit on EmoBank, check on EmoBank test, score the test speeches."""
    output_dir = cfg.stage_dir("teacher")
    pf.set_lexicon(pf.load_lexicon(cfg.lexicon_dir))
    embedder = SifEmbedder(AlignedEmbeddings.load(cfg.stage_dir("embeddings")))
    emobank = load_emobank(cfg.emobank_path)
    fit = emobank[emobank["split"].isin(["train", "dev"])].reset_index(drop=True)
    test = emobank[emobank["split"] == "test"].reset_index(drop=True)

    teacher = Teacher(cfg.seed)
    report: dict[str, object] = {"fit": teacher.fit(*emobank_inputs(fit, embedder), {axis: fit[axis].to_numpy() for axis in AXES})}
    test_pred = teacher.predict(*emobank_inputs(test, embedder))
    report["emobank_test_ccc"] = {axis: ccc(test_pred[axis], test[axis].to_numpy()) for axis in AXES}
    print(f"  EmoBank test CCC: {report['emobank_test_ccc']}", flush=True)
    joblib.dump(teacher, output_dir / "teacher.joblib")

    speeches = load_columns(cfg, "test", ["id", "source", "clean_text", *pf.TRANSFER_COLUMNS])
    sentences = explode_sentences(speeches)
    print(f"  speeches={len(speeches)} sentences={len(sentences)}", flush=True)
    scores = score_sentences(teacher, sentences, speeches, embedder, build_french_to_english(cfg.lexicon_dir))

    per_speech = weighted_by_row(sentences.reset_index(drop=True), pd.DataFrame(scores), len(speeches))
    reference = json.loads((cfg.stage_dir("emobank_proxy") / "calibration.json").read_text(encoding="utf-8"))["reference"]
    output = pd.DataFrame({"id": speeches["id"], "source": speeches["source"]})
    french = speeches["source"].map(SOURCE_LANGUAGE).eq("fr").to_numpy()
    report["test_by_language_std_raw"] = {}
    for axis in AXES:
        values = per_speech[axis].to_numpy()
        values = np.where(np.isfinite(values), values, np.nanmean(values))  # speeches with no sentence
        output[f"proxy_{axis}_v4_raw"] = values
        output[f"proxy_{axis}_v4"] = calibrate_to_reference(values, reference[axis]["mean"], reference[axis]["std"])
        report["test_by_language_std_raw"][axis] = {
            "fr": float(values[french].std()),
            "en": float(values[~french].std()),
            "ratio_fr_en": float(values[french].std() / values[~french].std()),
        }
    output.to_csv(output_dir / "test_targets.csv", index=False)
    (output_dir / "teacher_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
