"""Text utilities shared by several stages: tokenising, sentence splitting, aggregation.

Two tokenisers exist on purpose and must not be merged:
- :func:`embedding_tokens` lower-cases and strips accents. It is the vocabulary
  of the Word2Vec models, the bilingual dictionary and the SIF embedder.
- The sentence lexicon keeps its own tokenizer (``features.lexicon``) because
  French stemming needs the accents.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
# A sentence ends at ".", "!" or "?" followed by whitespace, or at a line break.
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def strip_accents(value: str) -> str:
    """Remove combining accents: ``"élève"`` -> ``"eleve"``."""
    decomposed = unicodedata.normalize("NFD", value)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def normalize_word(value: str) -> str:
    return strip_accents(str(value).strip().lower())


def embedding_tokens(text: str) -> list[str]:
    """Lower-cased, accent-free word tokens (the Word2Vec vocabulary). Non-strings give ``[]``."""
    if not isinstance(text, str):
        return []
    return [normalize_word(token) for token in WORD_RE.findall(text)]


def sentence_chunks(text: str) -> list[str]:
    """Split a speech into non-empty sentences."""
    return [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]


def translate_tokens(text: object, mapping: dict[str, str]) -> str:
    """Word-by-word French -> English translation through the bilingual NRC dictionary.

    Unknown words are kept, so the English TF-IDF models still see names and numbers.
    """
    if not isinstance(text, str) or not mapping:
        return ""
    return " ".join(mapping.get(token, token) for token in embedding_tokens(text))


def explode_sentences(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per scorable sentence of ``frame`` (columns ``source``, ``clean_text``).

    Returns ``row`` (position of the speech in ``frame``), ``source``,
    ``clean_text`` (the sentence) and ``words`` (its token count, the weight used
    by :func:`weighted_by_row`). Sentences without any word are dropped.
    """
    rows, sources, texts, words = [], [], [], []
    for position, (source, text) in enumerate(zip(frame["source"], frame["clean_text"])):
        if not isinstance(text, str):
            continue
        for sentence in sentence_chunks(text):
            count = len(embedding_tokens(sentence))
            if count:
                rows.append(position)
                sources.append(source)
                texts.append(sentence)
                words.append(count)
    return pd.DataFrame({"row": rows, "source": sources, "clean_text": texts, "words": np.asarray(words, dtype=np.float64)})


def weighted_by_row(sentences: pd.DataFrame, scores: pd.DataFrame, n_rows: int) -> pd.DataFrame:
    """Word-weighted mean of each score column per speech.

    The target is a "chunks weighted mean", so sentence scores are averaged per
    speech with their word counts as weights. NaN scores are skipped, and speeches
    with no valid sentence get NaN. ``chunk_words`` holds each speech's total weight.
    """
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
