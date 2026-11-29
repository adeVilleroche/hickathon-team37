"""Cross-lingual word embeddings trained from scratch on the competition text.

Pretrained models are not allowed, so one Word2Vec model is trained per language
on the train+test speeches. The English space is then rotated onto the French
one with orthogonal Procrustes, using single-word NRC-VAD translation pairs as
anchors. A model fitted on English vectors (EmoBank) can then read French speeches.

Stage ``embeddings`` writes:
- ``w2v_fr.model``, ``w2v_en.model``: the two Word2Vec models;
- ``procrustes.npz``: the English -> French rotation;
- ``{train,test}_emb_full.npy`` and ``{train,test}_ids.npy``: unit-norm mean
  word vectors of every speech, reused by ``emobank_proxy``;
- ``alignment.json``, ``meta.json``: anchor count and cosine before/after alignment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

from hickathon_team37.config import PipelineConfig
from hickathon_team37.data import SOURCE_LANGUAGE, load_anchor_pairs, load_texts
from hickathon_team37.text import embedding_tokens

WORD2VEC_PARAMS = {"vector_size": 100, "window": 5, "min_count": 5, "sg": 0, "epochs": 5}
SIF_A = 1e-3  # smoothing constant of smooth-inverse-frequency weights (Arora et al. 2017)


# --------------------------------------------------------------------------- training and alignment


class TokenizedCorpus:
    """Re-iterable corpus of token lists, as Word2Vec needs several passes."""

    def __init__(self, texts: pd.Series) -> None:
        self.texts = texts

    def __iter__(self):
        for text in self.texts:
            tokens = embedding_tokens(text)
            if tokens:
                yield tokens

    def __len__(self) -> int:
        return len(self.texts)


def train_language_model(texts: pd.Series, language: str, workers: int, seed: int) -> Word2Vec:
    corpus = TokenizedCorpus(texts)
    print(f"  training word2vec[{language}] on {len(corpus)} speeches", flush=True)
    return Word2Vec(sentences=corpus, workers=workers, seed=seed, **WORD2VEC_PARAMS)


def unit_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def build_anchor_matrices(
    pairs: list[tuple[str, str]], french_model: Word2Vec, english_model: Word2Vec
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]]:
    """Unit-norm (English, French) vectors of the anchor pairs found in both vocabularies."""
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
        raise ValueError("not enough bilingual anchors overlap the trained vocabularies")
    return (
        unit_normalize(np.asarray(english_rows, dtype=np.float64)),
        unit_normalize(np.asarray(french_rows, dtype=np.float64)),
        used,
    )


def orthogonal_procrustes(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation ``R`` minimising ``||source @ R - target||`` (closed form via SVD)."""
    u, _, vt = np.linalg.svd(source.T @ target, full_matrices=False)
    return u @ vt


def alignment_report(english: np.ndarray, french: np.ndarray, rotation: np.ndarray) -> dict[str, float]:
    before = float(np.mean(np.sum(english * french, axis=1)))
    aligned = unit_normalize(english @ rotation)
    after = float(np.mean(np.sum(aligned * french, axis=1)))
    return {"anchors": len(english), "mean_cosine_before": before, "mean_cosine_after": after}


# --------------------------------------------------------------------------- using the embeddings


def embed_documents(texts: pd.Series, model: Word2Vec, rotation: np.ndarray | None, dim: int) -> np.ndarray:
    """Unit-norm mean word vector of each text (rotated into the French space if ``rotation``)."""
    vocab = model.wv.key_to_index
    output = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        token_ids = [vocab[token] for token in embedding_tokens(text) if token in vocab]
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


@dataclass
class AlignedEmbeddings:
    """The two Word2Vec models and the rotation that maps English vectors into the French space."""

    french: Word2Vec
    english: Word2Vec
    rotation: np.ndarray

    @classmethod
    def load(cls, directory: Path) -> "AlignedEmbeddings":
        french = Word2Vec.load(str(directory / "w2v_fr.model"))
        english = Word2Vec.load(str(directory / "w2v_en.model"))
        with np.load(directory / "procrustes.npz") as archive:
            rotation = archive["rotation"]
        return cls(french, english, rotation)

    @property
    def dim(self) -> int:
        return int(self.rotation.shape[0])

    def embed_english(self, texts: pd.Series) -> np.ndarray:
        return embed_documents(texts, self.english, self.rotation, self.dim)

    def embed_frame(self, frame: pd.DataFrame) -> np.ndarray:
        """Mean-vector embedding of every row (``source``, ``clean_text``), each with its language's model."""
        language = frame["source"].map(SOURCE_LANGUAGE)
        embeddings = np.zeros((len(frame), self.dim), dtype=np.float32)
        for code, model in (("fr", self.french), ("en", self.english)):
            mask = (language == code).to_numpy()
            if mask.any():
                embeddings[mask] = embed_documents(
                    frame.loc[mask, "clean_text"], model, self.rotation if code == "en" else None, self.dim
                )
        return embeddings


class SifEmbedder:
    """Smooth-inverse-frequency weighted mean of word vectors, in the French-aligned space.

    Frequent words get weight ``a / (a + p(word))``, which keeps sentence vectors
    from being dominated by function words. English vectors are rotated, so one
    model reads both languages.
    """

    def __init__(self, embeddings: AlignedEmbeddings) -> None:
        self.models = {"fr": (embeddings.french.wv, None), "en": (embeddings.english.wv, embeddings.rotation)}
        self.word_probability = {}
        for language, (kv, _) in self.models.items():
            counts = np.array([kv.get_vecattr(word, "count") for word in kv.index_to_key], dtype=np.float64)
            self.word_probability[language] = counts / counts.sum()

    def embed(self, texts: list[str], language: str) -> np.ndarray:
        kv, rotation = self.models[language]
        probability = self.word_probability[language]
        output = np.zeros((len(texts), kv.vector_size), dtype=np.float64)
        for row, text in enumerate(texts):
            ids = [kv.key_to_index[token] for token in embedding_tokens(text) if token in kv.key_to_index]
            if ids:
                weights = SIF_A / (SIF_A + probability[ids])
                output[row] = (kv.vectors[ids] * weights[:, None]).sum(axis=0) / weights.sum()
        return output @ rotation if rotation is not None else output


# --------------------------------------------------------------------------- stage


def run(cfg: PipelineConfig) -> None:
    """Stage ``embeddings``: train, align, and embed every speech."""
    output_dir = cfg.stage_dir("embeddings")
    frames = {split: load_texts(cfg, split) for split in ("train", "test")}
    combined = pd.concat(list(frames.values()), ignore_index=True)
    language = combined["source"].map(SOURCE_LANGUAGE)
    models = {
        code: train_language_model(combined.loc[language == code, "clean_text"], code, cfg.workers, cfg.seed)
        for code in ("fr", "en")
    }
    for code, model in models.items():
        model.save(str(output_dir / f"w2v_{code}.model"))

    pairs = load_anchor_pairs(cfg.lexicon_dir)
    english_anchors, french_anchors, _ = build_anchor_matrices(pairs, models["fr"], models["en"])
    rotation = orthogonal_procrustes(english_anchors, french_anchors)
    report = alignment_report(english_anchors, french_anchors, rotation)
    report["pairs_total"] = len(pairs)
    np.savez(output_dir / "procrustes.npz", rotation=rotation)
    (output_dir / "alignment.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"  procrustes anchors={report['anchors']} "
        f"cosine {report['mean_cosine_before']:.4f} -> {report['mean_cosine_after']:.4f}",
        flush=True,
    )

    aligned = AlignedEmbeddings(models["fr"], models["en"], rotation)
    for split, frame in frames.items():
        np.save(output_dir / f"{split}_emb_full.npy", aligned.embed_frame(frame))
        np.save(output_dir / f"{split}_ids.npy", frame["id"].to_numpy())
    meta = {"dim": aligned.dim, **{f"{split}_rows": len(frame) for split, frame in frames.items()}, "alignment": report}
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
