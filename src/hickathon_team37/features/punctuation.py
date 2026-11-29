"""Punctuation cues, and their mapping between corpora with different punctuation habits.

Raw punctuation densities differ by orders of magnitude between corpora ("!" per
word: EmoBank 0.006, French transcripts 0.055, US Congress 0.0). Transcription
conventions make raw counts a corpus marker rather than an emotion cue. So
:func:`map_to_reference` replaces each cue by its within-source percentile,
mapped onto EmoBank's distribution of the same cue.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PUNCT_RE = re.compile(r"[!?…]|\.{2,}")
PUNCT_COLUMNS = ("excl", "quest", "ellipsis", "caps", "has_excl", "has_quest")


def strip_punctuation(texts: list[str]) -> list[str]:
    """Replace "!", "?", "…" and runs of dots by a space (input of the teacher's TF-IDF)."""
    return [PUNCT_RE.sub(" ", text) for text in texts]


def punctuation_frame(texts: list[str]) -> pd.DataFrame:
    """Per-word densities of "!", "?", ellipses and all-caps words, plus "!"/"?" presence."""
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


def map_columns_to_reference(raw: np.ndarray, groups: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """:func:`map_to_reference` applied to every column of ``raw`` against the same column of ``reference``."""
    return np.column_stack([map_to_reference(raw[:, k], groups, reference[:, k]) for k in range(raw.shape[1])])
