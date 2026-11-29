"""Rebuild the v3 pseudo-target recipe (the 0.55 valence submission) on the test split.

v3 blended three components with hand-set weights, before any leaderboard
feedback:
- the native-language, negation-aware sentence lexicon (``proxy_*_v2``),
  weight 0.4, down-weighted when lexicon coverage is below 15%;
- the cross-lingual embedding EmoBank model, weight 0.25;
- the EmoBank TF-IDF model, weight 0.35 (dictionary-translated on French).

The lexicon is first calibrated to the EmoBank dev mean/std, and so is the
blend. ``blend_axis`` is restored unchanged from ``hybrid_targets`` (snapshot
``1194c65``). Offline, this rebuild matches the original 0.55 file at r = 0.94
on valence: 0.99 on English, 0.945 on French. The remainder comes from the old
XGBoost step and embeddings that were later overwritten.

In v8 the recipe's valence is one of the three components of the ParlaSent
stack (``models.parlasent``): on the test speeches via :func:`build`, and on
ParlaSent sentences via :func:`blend_axis`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from hickathon_team37.metrics import calibrate_to_reference

from hickathon_team37.data import AXES


@dataclass(frozen=True)
class V3Weights:
    """Hand-set v3 weights. The lexicon weight shrinks linearly below ``coverage_floor``."""

    weight_lexicon: float = 0.4
    weight_embedding: float = 0.25
    weight_tfidf: float = 0.35
    coverage_floor: float = 0.15


V3_WEIGHTS = V3Weights()


def blend_axis(
    frame: pd.DataFrame,
    axis: str,
    weights: V3Weights = V3_WEIGHTS,
    reference: dict[str, float] | None = None,
) -> pd.Series:
    """Coverage-weighted average of the sentence lexicon, embedding and TF-IDF scores of one axis.

    ``frame`` holds ``proxy_{axis}_v2``, ``sent_coverage``, ``emo_emb_{axis}[_cal]``
    and ``emo_tfidf_{axis}[_cal]``. Missing components drop out of the average.
    """
    lexicon_values = frame[f"proxy_{axis}_v2"].to_numpy(dtype=np.float64)
    if reference is not None:
        lexicon_values = calibrate_to_reference(lexicon_values, reference["mean"], reference["std"])
    coverage = frame["sent_coverage"].to_numpy(dtype=np.float64)
    reliability = np.clip(coverage / max(weights.coverage_floor, 1e-6), 0.0, 1.0)
    suffix = "_cal" if reference is not None else ""
    if f"emo_emb_{axis}{suffix}" not in frame:
        suffix = "_cal" if f"emo_emb_{axis}_cal" in frame else ""
    embedding = frame[f"emo_emb_{axis}{suffix}"].to_numpy(dtype=np.float64)
    tfidf = frame[f"emo_tfidf_{axis}{suffix}"].to_numpy(dtype=np.float64)
    tfidf_valid = np.isfinite(tfidf)
    lexicon_finite = np.isfinite(lexicon_values)
    embedding_finite = np.isfinite(embedding)
    weight_lexicon = weights.weight_lexicon * reliability
    weight_lexicon = np.where(lexicon_finite, weight_lexicon, 0.0)
    weight_embedding = np.where(embedding_finite, np.full_like(embedding, weights.weight_embedding), 0.0)
    weight_tfidf = np.where(tfidf_valid, np.full_like(tfidf, weights.weight_tfidf), 0.0)
    total = weight_lexicon + weight_embedding + weight_tfidf
    numerator = (
        weight_lexicon * np.nan_to_num(lexicon_values)
        + weight_embedding * np.nan_to_num(embedding)
        + weight_tfidf * np.nan_to_num(tfidf)
    )
    fallback = np.where(embedding_finite, embedding, lexicon_values)
    blended = np.where(total > 0.0, numerator / np.maximum(total, 1e-12), fallback)
    blended = np.clip(blended, 0.0, 1.0)
    return pd.Series(blended, index=frame.index, name=f"proxy_{axis}_v3")


def build(ids: np.ndarray, lexicon_path: Path, emobank_dir: Path) -> pd.DataFrame:
    """v3 targets for ``ids``, rescaled to the EmoBank dev reference."""
    lexicon = pd.read_csv(lexicon_path, usecols=["id", "sent_coverage", "proxy_valence_v2", "proxy_arousal_v2"])
    emobank = pd.read_csv(
        emobank_dir / "test_pred.csv",
        usecols=["id", *(f"emo_{m}_{a}_cal" for m in ("emb", "tfidf") for a in AXES)],
    )
    frame = pd.DataFrame({"id": ids}).merge(lexicon, on="id", how="left").merge(emobank, on="id", how="left")
    if len(frame) != len(ids) or frame["proxy_valence_v2"].isna().any():
        raise ValueError("sentence-lexicon scores do not cover every test id")
    frame["sent_coverage"] = frame["sent_coverage"].fillna(0.0)
    reference = json.loads((emobank_dir / "calibration.json").read_text(encoding="utf-8"))["reference"]
    output = pd.DataFrame({"id": ids})
    for axis in AXES:
        stats = reference[axis]
        raw = blend_axis(frame, axis, V3_WEIGHTS, stats).to_numpy()
        output[f"proxy_{axis}_v3"] = calibrate_to_reference(raw, stats["mean"], stats["std"])
    return output
