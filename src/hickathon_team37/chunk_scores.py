"""Phase 3: score speeches chunk by chunk with the EmoBank models.

The target is named "chunks weighted mean", and EmoBank models are trained on
single sentences, yet ``emobank_proxy`` applies them to whole speeches. Here
each speech is split into sentences (the same splitter as
``sentence_lexicon``). Every sentence is scored with the EmoBank embedding and
TF-IDF Ridge models, and the scores are combined per speech as a
word-count-weighted mean. Speeches with no scorable sentence keep their
speech-level prediction.

The output has the same raw columns as ``emobank_proxy`` (``emo_emb_*``,
``emo_tfidf_*``), so ``blend_targets --chunk-dir`` can use it in place of the
speech-level scores. French TF-IDF on French rows is still replaced by the
speech-level bridge in the blend, as in v4.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hickathon_team37.embeddings import tokenize
from hickathon_team37.emobank_proxy import build_french_to_english, load_aligned_models, predict_competition
from hickathon_team37.sentence_lexicon import sentence_chunks

AXES = ("valence", "arousal")
SCORE_COLUMNS = [f"emo_{model}_{axis}" for model in ("emb", "tfidf") for axis in AXES]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lexicon-dir", type=Path, default=Path("data/lexicons"))
    parser.add_argument("--embeddings-dir", type=Path, default=Path("outputs/embeddings_w2v"))
    parser.add_argument("--emobank-dir", type=Path, default=Path("outputs/emobank_w2v"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/chunk_scores"))
    parser.add_argument("--batch-sentences", type=int, default=250_000)
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args()


def explode_sentences(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per scorable sentence: ``row`` (position in ``frame``), ``source``, ``clean_text``, ``words``."""
    rows, sources, texts, words = [], [], [], []
    for position, (source, text) in enumerate(zip(frame["source"], frame["clean_text"])):
        if not isinstance(text, str):
            continue
        for sentence in sentence_chunks(text):
            count = len(tokenize(sentence))
            if count:
                rows.append(position)
                sources.append(source)
                texts.append(sentence)
                words.append(count)
    return pd.DataFrame({"row": rows, "source": sources, "clean_text": texts, "words": np.asarray(words, dtype=np.float64)})


def weighted_by_row(sentences: pd.DataFrame, scores: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    """Word-weighted mean of each score column per speech; NaN where a speech has no sentence."""
    output = {}
    weights = sentences["words"].to_numpy()
    rows = sentences["row"].to_numpy()
    total = np.bincount(rows, weights=weights, minlength=n_rows)
    for column in scores.columns:
        values = scores[column].to_numpy(dtype=np.float64)
        valid = np.isfinite(values)
        numerator = np.bincount(rows[valid], weights=(values * weights)[valid], minlength=n_rows)
        denominator = np.bincount(rows[valid], weights=weights[valid], minlength=n_rows)
        with np.errstate(invalid="ignore", divide="ignore"):
            output[column] = np.where(denominator > 0, numerator / denominator, np.nan)
    output["chunk_words"] = total
    return pd.DataFrame(output)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.data_dir / "x_test_final.csv", usecols=["id", "source", "clean_text"], nrows=args.max_rows)
    sentences = explode_sentences(frame)
    print(f"speeches={len(frame)} sentences={len(sentences)}", flush=True)

    french, english, rotation, dim = load_aligned_models(args.embeddings_dir)
    embedding_models = {axis: joblib.load(args.emobank_dir / f"embedding_{axis}.joblib") for axis in AXES}
    tfidf_models = {axis: joblib.load(args.emobank_dir / f"tfidf_{axis}.joblib") for axis in AXES}
    french_to_english = build_french_to_english(args.lexicon_dir)

    parts = []
    for start in range(0, len(sentences), args.batch_sentences):
        batch = sentences.iloc[start : start + args.batch_sentences]
        scored = predict_competition(
            batch.assign(id=batch["row"]),
            french,
            english,
            rotation,
            dim,
            embedding_models,
            tfidf_models,
            None,
            french_to_english,
        )
        parts.append(scored[SCORE_COLUMNS])
        print(f"scored {min(start + args.batch_sentences, len(sentences))}/{len(sentences)} sentences", flush=True)
    scores = pd.concat(parts, ignore_index=True)

    chunked = weighted_by_row(sentences.reset_index(drop=True), scores, len(frame))
    speech_level = (
        pd.read_csv(args.emobank_dir / "test_pred.csv", usecols=["id", *SCORE_COLUMNS]).set_index("id").reindex(frame["id"]).reset_index(drop=True)
    )
    fallback = chunked[SCORE_COLUMNS].isna()
    output = chunked[SCORE_COLUMNS].where(~fallback, speech_level)
    output.insert(0, "id", frame["id"].to_numpy())
    output.insert(1, "source", frame["source"].to_numpy())
    output["chunk_words"] = chunked["chunk_words"]
    output.to_csv(args.output_dir / "test_pred.csv", index=False)

    english_rows = ~frame["source"].isin(["assemblee", "senat"]).to_numpy()
    summary = {
        column: float(np.corrcoef(output[column].to_numpy()[english_rows], speech_level[column].to_numpy()[english_rows])[0, 1])
        for column in SCORE_COLUMNS
    }
    print(f"fallback rows per column: {fallback.sum().to_dict()}", flush=True)
    print(f"r(chunk, speech-level) on English rows: {summary}", flush=True)
    print(f"wrote {args.output_dir / 'test_pred.csv'}", flush=True)


if __name__ == "__main__":
    main()
