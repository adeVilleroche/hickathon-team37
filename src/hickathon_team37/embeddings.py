from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from gensim.models import FastText, Word2Vec
from sklearn.decomposition import PCA

SOURCE_LANGUAGE = {
    "assemblee": "fr",
    "senat": "fr",
    "uk_commons": "en",
    "us_congress": "en",
}
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
TEXT_COLUMNS = ("id", "source", "clean_text")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train monolingual Word2Vec models and align the English space to "
            "the French space with orthogonal Procrustes using NRC bilingual anchors."
        )
    )
    parser.add_argument("--model-type", choices=("fasttext", "word2vec"), default="fasttext")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lexicon-dir", type=Path, default=Path("data/lexicons"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/embeddings"))
    parser.add_argument("--dim", type=int, default=100)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--sg", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pca-dims", type=int, default=32)
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args()


def strip_accents(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def normalize_word(value: str) -> str:
    return strip_accents(str(value).strip().lower())


def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    return [normalize_word(token) for token in WORD_RE.findall(text)]


class TokenizedCorpus:
    def __init__(self, texts: pd.Series) -> None:
        self.texts = texts

    def __iter__(self):
        for text in self.texts:
            tokens = tokenize(text)
            if tokens:
                yield tokens

    def __len__(self) -> int:
        return len(self.texts)


def load_split(data_dir: Path, name: str, max_rows: int | None) -> pd.DataFrame:
    frame = pd.read_csv(
        data_dir / name,
        usecols=list(TEXT_COLUMNS),
        dtype={"id": "int64", "source": "string"},
        nrows=max_rows,
    )
    if frame["source"].isna().any():
        raise ValueError(f"Missing source values in {name}")
    unknown = sorted(set(frame["source"]) - set(SOURCE_LANGUAGE))
    if unknown:
        raise ValueError(f"Unsupported sources in {name}: {unknown}")
    return frame


def train_language_model(
    texts: pd.Series, language: str, args: argparse.Namespace
) -> Word2Vec | FastText:
    corpus = TokenizedCorpus(texts)
    print(
        f"training {args.model_type}[{language}]: docs={len(corpus)} dim={args.dim} "
        f"epochs={args.epochs}",
        flush=True,
    )
    if args.model_type == "fasttext":
        return FastText(
            sentences=corpus,
            vector_size=args.dim,
            window=args.window,
            min_count=args.min_count,
            workers=args.workers,
            sg=args.sg,
            epochs=args.epochs,
            seed=args.seed,
            min_n=3,
            max_n=6,
        )
    else:
        return Word2Vec(
            sentences=corpus,
            vector_size=args.dim,
            window=args.window,
            min_count=args.min_count,
            workers=args.workers,
            sg=args.sg,
            epochs=args.epochs,
            seed=args.seed,
        )


def load_anchor_pairs(lexicon_dir: Path) -> list[tuple[str, str]]:
    path = (
        lexicon_dir
        / "NRC-VAD-Lexicon"
        / "NRC-VAD-Lexicon"
        / "NRC-VAD-Lexicon-ForVariousLanguages.txt"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing bilingual NRC lexicon: {path}")
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=["English Word", "French"],
        dtype=str,
        low_memory=False,
    )
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for english, french in frame.itertuples(index=False, name=None):
        if not isinstance(english, str) or not isinstance(french, str):
            continue
        english_tokens = tokenize(english)
        french_tokens = tokenize(french)
        if len(english_tokens) != 1 or len(french_tokens) != 1:
            continue
        pair = (english_tokens[0], french_tokens[0])
        if pair[0] == pair[1] or pair in seen:
            continue
        seen.add(pair)
        pairs.append(pair)
    return pairs


def unit_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def build_anchor_matrices(
    pairs: list[tuple[str, str]],
    french_model: Word2Vec,
    english_model: Word2Vec,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]]:
    french_vocab = french_model.wv.key_to_index
    english_vocab = english_model.wv.key_to_index
    english_rows: list[np.ndarray] = []
    french_rows: list[np.ndarray] = []
    used: list[tuple[str, str]] = []
    for english, french in pairs:
        if english not in english_vocab or french not in french_vocab:
            continue
        english_rows.append(english_model.wv[english])
        french_rows.append(french_model.wv[french])
        used.append((english, french))
    if len(used) < 2:
        raise ValueError("Not enough bilingual anchors overlap the trained vocabularies")
    return (
        unit_normalize(np.asarray(english_rows, dtype=np.float64)),
        unit_normalize(np.asarray(french_rows, dtype=np.float64)),
        used,
    )


def orthogonal_procrustes(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(source.T @ target, full_matrices=False)
    return u @ vt


def alignment_report(
    english: np.ndarray, french: np.ndarray, rotation: np.ndarray
) -> dict[str, float]:
    before = float(np.mean(np.sum(english * french, axis=1)))
    aligned = unit_normalize(english @ rotation)
    after = float(np.mean(np.sum(aligned * french, axis=1)))
    return {
        "anchors": len(english),
        "mean_cosine_before": before,
        "mean_cosine_after": after,
    }


def embed_documents(
    texts: pd.Series,
    model: Word2Vec | FastText,
    rotation: np.ndarray | None,
    dim: int,
) -> np.ndarray:
    is_fasttext = isinstance(model, FastText)
    vocab = model.wv.key_to_index if not is_fasttext else None
    output = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = tokenize(text)
        if is_fasttext:
            # FastText can embed any token using subwords
            valid_tokens = [t for t in tokens if len(t) > 0]
            if not valid_tokens:
                continue
            token_vectors = np.array([model.wv[t] for t in valid_tokens], dtype=np.float32)
            vector = token_vectors.mean(axis=0)
        else:
            token_ids = [vocab[token] for token in tokens if token in vocab]
            if not token_ids:
                continue
            vector = model.wv.vectors[token_ids].mean(axis=0)

        if rotation is not None:
            vector = vector @ rotation
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector = vector / norm
        output[row] = vector
    return output


def reduce_embeddings(
    train_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    pca_dims: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, PCA | None]:
    if pca_dims <= 0 or pca_dims >= train_embeddings.shape[1]:
        return train_embeddings, test_embeddings, None
    pca = PCA(n_components=pca_dims, random_state=seed)
    combined = np.vstack([train_embeddings, test_embeddings])
    pca.fit(combined)
    train_reduced = pca.transform(train_embeddings).astype(np.float32)
    test_reduced = pca.transform(test_embeddings).astype(np.float32)
    return train_reduced, test_reduced, pca


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_frame = load_split(args.data_dir, "x_train_final.csv", args.max_rows)
    test_frame = load_split(args.data_dir, "x_test_final.csv", args.max_rows)

    combined = pd.concat([train_frame, test_frame], ignore_index=True)
    combined["language"] = combined["source"].map(SOURCE_LANGUAGE)
    texts_by_language = {
        language: combined.loc[combined["language"] == language, "clean_text"]
        for language in ("fr", "en")
    }

    models = {
        language: train_language_model(texts, language, args)
        for language, texts in texts_by_language.items()
        if len(texts) > 0
    }
    for language, model in models.items():
        model.save(str(args.output_dir / f"w2v_{language}.model"))
        print(
            f"saved w2v_{language}.model vocab={len(model.wv)}",
            flush=True,
        )

    if "fr" not in models or "en" not in models:
        raise ValueError("Both French and English text are required for alignment")

    pairs = load_anchor_pairs(args.lexicon_dir)
    english_anchors, french_anchors, _used = build_anchor_matrices(
        pairs, models["fr"], models["en"]
    )
    rotation = orthogonal_procrustes(english_anchors, french_anchors)
    report = alignment_report(english_anchors, french_anchors, rotation)
    report["pairs_total"] = len(pairs)
    np.savez(
        args.output_dir / "procrustes.npz",
        rotation=rotation,
        french_mean=np.zeros(args.dim),
        english_mean=np.zeros(args.dim),
    )
    with (args.output_dir / "alignment.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(
        f"procrustes anchors={report['anchors']} "
        f"cosine {report['mean_cosine_before']:.4f} -> {report['mean_cosine_after']:.4f}",
        flush=True,
    )

    train_embeddings = np.zeros((len(train_frame), args.dim), dtype=np.float32)
    test_embeddings = np.zeros((len(test_frame), args.dim), dtype=np.float32)
    for language, model in models.items():
        rotation_for_language = rotation if language == "en" else None
        train_mask = train_frame["source"].map(SOURCE_LANGUAGE) == language
        test_mask = test_frame["source"].map(SOURCE_LANGUAGE) == language
        if train_mask.any():
            train_embeddings[train_mask.to_numpy()] = embed_documents(
                train_frame.loc[train_mask, "clean_text"],
                model,
                rotation_for_language,
                args.dim,
            )
        if test_mask.any():
            test_embeddings[test_mask.to_numpy()] = embed_documents(
                test_frame.loc[test_mask, "clean_text"],
                model,
                rotation_for_language,
                args.dim,
            )

    train_reduced, test_reduced, pca = reduce_embeddings(
        train_embeddings, test_embeddings, args.pca_dims, args.seed
    )
    np.save(args.output_dir / "train_emb_full.npy", train_embeddings)
    np.save(args.output_dir / "test_emb_full.npy", test_embeddings)
    np.save(args.output_dir / "train_emb.npy", train_reduced)
    np.save(args.output_dir / "test_emb.npy", test_reduced)
    np.save(args.output_dir / "train_ids.npy", train_frame["id"].to_numpy())
    np.save(args.output_dir / "test_ids.npy", test_frame["id"].to_numpy())
    if pca is not None:
        joblib.dump(pca, args.output_dir / "pca.joblib")
    meta = {
        "dim": args.dim,
        "pca_dims": int(train_reduced.shape[1]),
        "train_rows": len(train_frame),
        "test_rows": len(test_frame),
        "languages": sorted(models),
        "alignment": report,
    }
    with (args.output_dir / "meta.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    print(f"Wrote embeddings to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
