"""Bet 1: a stronger EmoBank teacher, applied sentence by sentence (v7).

Three components per axis are fitted on EmoBank train+dev. Their 5-fold
out-of-fold predictions feed a Ridge meta-model, so the stack weights are
learned on human labels, and EmoBank test checks it:

- ``tfidf``: word 1–2-gram and character 2–5-gram TF-IDF Ridge on text with
  "!", "?" and ellipses removed. Characters would otherwise carry the
  punctuation habits of each corpus into the model.
- ``sif``: Ridge on smooth-inverse-frequency weighted word2vec sentence
  vectors, in the French-aligned space. English vectors are rotated by the
  Procrustes map, so French sentences use the same model.
- ``portable_punct``: LightGBM on the portable NRC/context features plus
  explicit punctuation cues ("!", "?", ellipsis and capitals densities, and
  "!"/"?" presence).

Punctuation is used as follows on competition sentences. Raw densities differ
by orders of magnitude between corpora ("!" per word: EmoBank 0.006, French
transcripts 0.055, US Congress 0.0). So each cue is replaced by its
within-source percentile, mapped onto EmoBank's distribution of the same cue.
The mapping uses unlabeled competition text only.

Speeches are split into sentences (``sentence_lexicon.sentence_chunks``):
- English sentences use their own recomputed portable features;
- French sentences use the speech's shipped organizer features, which were
  computed on the English translation, and dictionary-translated text for
  TF-IDF.

Sentence scores are word-weighted per speech (``chunk_scores``). The output
columns follow the v4 naming, so ``final_submission --v4-dir`` can use it.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from hickathon_team37.chunk_scores import explode_sentences, weighted_by_row
from hickathon_team37.embeddings import SOURCE_LANGUAGE, tokenize
from hickathon_team37.emobank_proxy import build_french_to_english, load_aligned_models, load_emobank, translate_tokens
from hickathon_team37.metrics import apply_affine, calibrate_to_reference, ccc, fit_affine_calibration
from hickathon_team37 import portable_features as pf

AXES = ("valence", "arousal")
COMPONENTS = ("tfidf", "sif", "portable_punct")
PUNCT_RE = re.compile(r"[!?…]|\.{2,}")
PUNCT_COLUMNS = ("excl", "quest", "ellipsis", "caps", "has_excl", "has_quest")
SIF_A = 1e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lexicon-dir", type=Path, default=Path("data/lexicons"))
    parser.add_argument("--emobank-path", type=Path, default=Path("data/emobank/emobank.csv"))
    parser.add_argument("--embeddings-dir", type=Path, default=Path("outputs/embeddings_w2v"))
    parser.add_argument("--reference", type=Path, default=Path("outputs/emobank_w2v/calibration.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/targets_v7"))
    parser.add_argument("--batch-sentences", type=int, default=200_000)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# --------------------------------------------------------------------------- features


def strip_punctuation(texts: list[str]) -> list[str]:
    return [PUNCT_RE.sub(" ", text) for text in texts]


def punctuation_frame(texts: list[str]) -> pd.DataFrame:
    rows = []
    for text in texts:
        words = text.split()
        n = max(len(words), 1)
        rows.append(
            (
                text.count("!") / n,
                text.count("?") / n,
                (text.count("...") + text.count("…")) / n,
                sum(word.isupper() and len(word) > 1 for word in words) / n,
                float("!" in text),
                float("?" in text),
            )
        )
    return pd.DataFrame(rows, columns=list(PUNCT_COLUMNS))


def map_to_reference(values: np.ndarray, groups: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Within-group mid-rank percentile, mapped onto the reference distribution's quantiles."""
    mapped = np.empty(len(values), dtype=np.float64)
    for group in np.unique(groups):
        mask = groups == group
        percentile = (rankdata(values[mask], method="average") - 0.5) / mask.sum()
        mapped[mask] = np.quantile(reference, percentile)
    return mapped


class SifEmbedder:
    """SIF-weighted mean of word2vec vectors in the French-aligned space."""

    def __init__(self, french, english, rotation: np.ndarray) -> None:
        self.models = {"fr": (french.wv, None), "en": (english.wv, rotation)}
        self.word_probability = {}
        for language, (kv, _) in self.models.items():
            counts = np.array([kv.get_vecattr(word, "count") for word in kv.index_to_key], dtype=np.float64)
            self.word_probability[language] = counts / counts.sum()

    def embed(self, texts: list[str], language: str) -> np.ndarray:
        kv, rotation = self.models[language]
        probability = self.word_probability[language]
        output = np.zeros((len(texts), kv.vector_size), dtype=np.float64)
        for row, text in enumerate(texts):
            ids = [kv.key_to_index[token] for token in tokenize(text) if token in kv.key_to_index]
            if ids:
                weights = SIF_A / (SIF_A + probability[ids])
                output[row] = (kv.vectors[ids] * weights[:, None]).sum(axis=0) / weights.sum()
        return output @ rotation if rotation is not None else output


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


# --------------------------------------------------------------------------- teacher


class Teacher:
    def __init__(self, embedder: SifEmbedder, seed: int) -> None:
        self.embedder = embedder
        self.seed = seed
        self.models: dict[str, dict[str, object]] = {}
        self.meta: dict[str, Ridge] = {}
        self.calibration: dict[str, tuple[float, float]] = {}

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
        inputs = self.component_inputs(texts, portable, punct, embeddings, fit=True)
        folds = list(KFold(5, shuffle=True, random_state=self.seed).split(texts))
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


# --------------------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pf.set_lexicon(pf.load_lexicon(args.lexicon_dir))
    french, english, rotation, _ = load_aligned_models(args.embeddings_dir)
    embedder = SifEmbedder(french, english, rotation)

    emobank = load_emobank(args.emobank_path)
    fit = emobank[emobank["split"].isin(["train", "dev"])].reset_index(drop=True)
    test = emobank[emobank["split"] == "test"].reset_index(drop=True)

    def emobank_inputs(frame: pd.DataFrame):
        texts = frame["text"].tolist()
        return (
            texts,
            pf.compute_frame(frame["text"])[pf.TRANSFER_COLUMNS].to_numpy(dtype=np.float64),
            punctuation_frame(texts).to_numpy(),
            embedder.embed(texts, "en"),
        )

    fit_inputs, test_inputs = emobank_inputs(fit), emobank_inputs(test)
    teacher = Teacher(embedder, args.seed)
    report: dict[str, object] = {"fit": teacher.fit(*fit_inputs, {axis: fit[axis].to_numpy() for axis in AXES})}
    test_pred = teacher.predict(*test_inputs)
    report["emobank_test_ccc"] = {axis: ccc(test_pred[axis], test[axis].to_numpy()) for axis in AXES}
    print(f"EmoBank test CCC: {report['emobank_test_ccc']}", flush=True)
    emobank_punct = fit_inputs[2]

    speeches = pd.read_csv(
        args.data_dir / "x_test_final.csv", usecols=["id", "source", "clean_text", *pf.TRANSFER_COLUMNS], nrows=args.max_rows
    )
    sentences = explode_sentences(speeches)
    language = sentences["source"].map(SOURCE_LANGUAGE).to_numpy()
    print(f"speeches={len(speeches)} sentences={len(sentences)}", flush=True)

    raw_punct = punctuation_frame(sentences["clean_text"].tolist()).to_numpy()
    groups = sentences["source"].to_numpy()
    punct = np.column_stack(
        [map_to_reference(raw_punct[:, k], groups, emobank_punct[:, k]) for k in range(raw_punct.shape[1])]
    )

    french_to_english = build_french_to_english(args.lexicon_dir)
    organizer = speeches[pf.TRANSFER_COLUMNS].to_numpy(dtype=np.float64)
    scores = {axis: np.empty(len(sentences)) for axis in AXES}
    for start in range(0, len(sentences), args.batch_sentences):
        stop = min(start + args.batch_sentences, len(sentences))
        batch = sentences.iloc[start:stop]
        texts = batch["clean_text"].tolist()
        batch_language = language[start:stop]
        portable = np.empty((len(batch), len(pf.TRANSFER_COLUMNS)))
        embeddings = np.empty((len(batch), english.wv.vector_size))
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
                portable[mask] = organizer[batch["row"].to_numpy()[mask]]
                for i, text in zip(np.flatnonzero(mask), subset):
                    model_texts[i] = translate_tokens(text, french_to_english)
        predicted = teacher.predict(model_texts, portable, punct[start:stop], embeddings)
        for axis in AXES:
            scores[axis][start:stop] = predicted[axis]
        print(f"scored {stop}/{len(sentences)} sentences", flush=True)

    per_speech = weighted_by_row(sentences.reset_index(drop=True), pd.DataFrame(scores), len(speeches))
    reference = json.loads(args.reference.read_text(encoding="utf-8"))["reference"]
    output = pd.DataFrame({"id": speeches["id"], "source": speeches["source"]})
    speech_french = speeches["source"].map(SOURCE_LANGUAGE).eq("fr").to_numpy()
    report["test_by_language_std_raw"] = {}
    for axis in AXES:
        values = per_speech[axis].to_numpy()
        values = np.where(np.isfinite(values), values, np.nanmean(values))  # speeches with no sentence
        output[f"proxy_{axis}_v4_raw"] = values
        output[f"proxy_{axis}_v4"] = calibrate_to_reference(values, reference[axis]["mean"], reference[axis]["std"])
        report["test_by_language_std_raw"][axis] = {
            "fr": float(values[speech_french].std()),
            "en": float(values[~speech_french].std()),
            "ratio_fr_en": float(values[speech_french].std() / values[~speech_french].std()),
        }
    output.to_csv(args.output_dir / "test_targets.csv", index=False)
    (args.output_dir / "teacher_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("emobank_test_ccc", "test_by_language_std_raw")}, indent=2), flush=True)
    print(f"wrote {args.output_dir / 'test_targets.csv'}", flush=True)


if __name__ == "__main__":
    main()
