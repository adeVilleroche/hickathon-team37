"""Recompute the organizers' NRC (family B) and lexical-context (family H)
features from English text.

The competition CSVs ship these columns for every row, computed on the
organizers' English translation (``text_en``) of each speech, so they live on a
single English NRC-VAD v2.1 scale for all four sources. Recomputing the same
formulas on EmoBank sentences lets a model trained on EmoBank's human
valence/arousal labels be applied to French and English speeches alike,
through the provided columns, without any word-by-word translation.

Formulas follow ``data/Features_dictionary_EN_FR.xlsx``. The organizers'
tokenizer and cue lists are not published, so ``fidelity`` reports how closely
this reimplementation matches the shipped columns on English rows.
"""

from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|\.{2,}|…|[!?]{2,}|[^\sa-z0-9]")
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

NEGATIONS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "nowhere", "cannot", "without", "n't", "don't", "doesn't", "didn't",
    "isn't", "aren't", "wasn't", "weren't", "won't", "wouldn't", "can't",
    "couldn't", "shouldn't", "hasn't", "haven't", "hadn't",
}
INTENSIFIERS = {
    "very", "extremely", "deeply", "strongly", "utterly", "really",
    "absolutely", "completely", "totally", "highly", "so", "too", "most",
    "particularly", "especially", "truly", "entirely", "incredibly",
}

B_AXES = ("V", "A", "D")
B_STATS = (
    "mean", "std", "min", "max", "median", "q10", "q90",
    "fraction_below_040", "fraction_above_060", "mean_abs_neutral",
)
B_COLUMNS = ["nrc_hit_count_log", "nrc_word_coverage"] + [
    f"nrc_{axis}_{stat}" for axis in B_AXES for stat in B_STATS
]
H_COLUMNS = [
    "ctx_negative_high_arousal_fraction",
    "ctx_positive_high_arousal_fraction",
    "ctx_extreme_negative_fraction",
    "ctx_extreme_positive_fraction",
    "ctx_high_arousal_fraction",
    "ctx_valence_std_high_arousal",
    "ctx_arousal_mean_negative",
    "ctx_arousal_mean_positive",
    "ctx_valence_abs_neutral_q90",
    "ctx_arousal_abs_neutral_q90",
    "ctx_lexical_emotional_magnitude_mean",
    "ctx_valence_abs_adjacent_change",
    "ctx_arousal_abs_adjacent_change",
    "ctx_emotional_run_mean",
    "ctx_emotional_run_max",
    "ctx_emotional_word_density_first_third",
    "ctx_emotional_word_density_last_third",
    "ctx_emotional_first_last_gap",
    "ctx_negation_scope_hit_fraction",
    "ctx_negation_scope_positive_fraction",
    "ctx_negation_scope_negative_fraction",
    "ctx_negation_scope_valence_mean",
    "ctx_negation_scope_arousal_mean",
    "ctx_intensifier_scope_hit_fraction",
    "ctx_intensifier_scope_magnitude_mean",
    "ctx_before_exclamation_arousal_mean",
    "ctx_after_question_valence_mean",
    "ctx_mixed_valence_local_fraction",
]
PORTABLE_COLUMNS = B_COLUMNS + H_COLUMNS

# Features whose value grows with text length (counts, extremes). EmoBank
# sentences are much shorter than speeches, so these do not transfer.
LENGTH_SENSITIVE = {
    "nrc_hit_count_log",
    *(f"nrc_{axis}_{stat}" for axis in B_AXES for stat in ("min", "max", "q10", "q90")),
    "ctx_emotional_run_max",
    "ctx_valence_abs_neutral_q90",
    "ctx_arousal_abs_neutral_q90",
}
# Features anchored on "!" / "?" tokens. Parliamentary transcripts use these as
# transcription conventions (interjections, "Très bien !"), far more often in the
# French sources than in English or EmoBank, so they act as a language marker
# rather than an emotion cue and blow up French arousal variance.
PUNCTUATION_ANCHORED = {
    "ctx_before_exclamation_arousal_mean",
    "ctx_after_question_valence_mean",
}
TRANSFER_COLUMNS = [
    column
    for column in PORTABLE_COLUMNS
    if column not in LENGTH_SENSITIVE and column not in PUNCTUATION_ANCHORED
]

_LEXICON: dict[str, tuple[float, float, float]] | None = None


def lexicon_path(lexicon_dir: Path) -> Path:
    return (
        lexicon_dir
        / "NRC-VAD-Lexicon-v2.1"
        / "NRC-VAD-Lexicon-v2.1"
        / "Unigrams"
        / "unigrams-NRC-VAD-Lexicon-v2.1.txt"
    )


def load_lexicon(lexicon_dir: Path) -> dict[str, tuple[float, float, float]]:
    path = lexicon_path(lexicon_dir)
    if not path.exists():
        raise FileNotFoundError(f"Missing NRC-VAD v2.1 lexicon: {path}")
    lexicon: dict[str, tuple[float, float, float]] = {}
    with path.open(encoding="utf-8", errors="ignore") as handle:
        next(handle, None)
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            try:
                scores = tuple((float(value) + 1.0) / 2.0 for value in parts[1:4])
            except ValueError:
                continue
            lexicon[parts[0].lower()] = scores  # type: ignore[assignment]
    return lexicon


def set_lexicon(lexicon: dict[str, tuple[float, float, float]]) -> None:
    global _LEXICON
    _LEXICON = lexicon
    _lookup.cache_clear()


@lru_cache(maxsize=500_000)
def _lookup(word: str) -> tuple[float, float, float] | None:
    assert _LEXICON is not None
    score = _LEXICON.get(word)
    if score is None and "'" in word:
        score = _LEXICON.get(word.split("'", 1)[0])
    return score


def _fraction(count: float, total: float) -> float:
    return float(count) / max(float(total), 1.0)


def _mean_or(values: list[float], default: float) -> float:
    return float(np.mean(values)) if values else default


def _runs(flags: list[bool]) -> list[int]:
    runs: list[int] = []
    current = 0
    for flag in flags:
        if flag:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def compute_features(text: str) -> dict[str, float]:
    if _LEXICON is None:
        raise RuntimeError("Call set_lexicon() before compute_features()")
    tokens = TOKEN_RE.findall(str(text).lower())
    is_word = [bool(WORD_RE.fullmatch(token)) for token in tokens]
    n_words = sum(is_word)
    scores = [_lookup(token) if word else None for token, word in zip(tokens, is_word)]
    hit_positions = [index for index, score in enumerate(scores) if score is not None]
    hits = np.asarray([scores[index] for index in hit_positions], dtype=np.float64)
    n_hits = len(hit_positions)

    row: dict[str, float] = {
        "nrc_hit_count_log": float(np.log1p(n_hits)),
        "nrc_word_coverage": _fraction(n_hits, n_words),
    }
    for axis_index, axis in enumerate(B_AXES):
        if n_hits:
            values = hits[:, axis_index]
            row.update(
                {
                    f"nrc_{axis}_mean": float(values.mean()),
                    f"nrc_{axis}_std": float(values.std()),
                    f"nrc_{axis}_min": float(values.min()),
                    f"nrc_{axis}_max": float(values.max()),
                    f"nrc_{axis}_median": float(np.median(values)),
                    f"nrc_{axis}_q10": float(np.quantile(values, 0.1)),
                    f"nrc_{axis}_q90": float(np.quantile(values, 0.9)),
                    f"nrc_{axis}_fraction_below_040": float(np.mean(values < 0.4)),
                    f"nrc_{axis}_fraction_above_060": float(np.mean(values > 0.6)),
                    f"nrc_{axis}_mean_abs_neutral": float(np.mean(np.abs(values - 0.5))),
                }
            )
        else:
            for stat in B_STATS:
                default = 0.0 if stat in {"std", "mean_abs_neutral"} or "fraction" in stat else 0.5
                row[f"nrc_{axis}_{stat}"] = default

    valence = hits[:, 0] if n_hits else np.empty(0)
    arousal = hits[:, 1] if n_hits else np.empty(0)
    high_arousal = arousal > 0.6
    row["ctx_negative_high_arousal_fraction"] = _fraction(np.sum((valence < 0.4) & high_arousal), n_hits)
    row["ctx_positive_high_arousal_fraction"] = _fraction(np.sum((valence > 0.6) & high_arousal), n_hits)
    row["ctx_extreme_negative_fraction"] = _fraction(np.sum(valence < 0.3), n_hits)
    row["ctx_extreme_positive_fraction"] = _fraction(np.sum(valence > 0.7), n_hits)
    row["ctx_high_arousal_fraction"] = _fraction(np.sum(high_arousal), n_hits)
    row["ctx_valence_std_high_arousal"] = float(valence[high_arousal].std()) if high_arousal.any() else 0.0
    row["ctx_arousal_mean_negative"] = _mean_or(list(arousal[valence < 0.4]), 0.5)
    row["ctx_arousal_mean_positive"] = _mean_or(list(arousal[valence > 0.6]), 0.5)
    row["ctx_valence_abs_neutral_q90"] = float(np.quantile(np.abs(valence - 0.5), 0.9)) if n_hits else 0.0
    row["ctx_arousal_abs_neutral_q90"] = float(np.quantile(np.abs(arousal - 0.5), 0.9)) if n_hits else 0.0
    row["ctx_lexical_emotional_magnitude_mean"] = (
        float(np.mean(np.hypot(valence - 0.5, arousal - 0.5))) if n_hits else 0.0
    )
    row["ctx_valence_abs_adjacent_change"] = float(np.mean(np.abs(np.diff(valence)))) if n_hits >= 2 else 0.0
    row["ctx_arousal_abs_adjacent_change"] = float(np.mean(np.abs(np.diff(arousal)))) if n_hits >= 2 else 0.0

    emotional = [
        score is not None and abs(score[0] - 0.5) > 0.10 for score in scores
    ]
    runs = _runs(emotional)
    row["ctx_emotional_run_mean"] = float(np.mean(runs)) if runs else 0.0
    row["ctx_emotional_run_max"] = float(max(runs)) if runs else 0.0
    n_tokens = len(tokens)
    third = max(n_tokens // 3, 1)
    first = _fraction(sum(emotional[:third]), third) if n_tokens else 0.0
    last = _fraction(sum(emotional[-third:]), third) if n_tokens else 0.0
    row["ctx_emotional_word_density_first_third"] = first
    row["ctx_emotional_word_density_last_third"] = last
    row["ctx_emotional_first_last_gap"] = last - first

    negation_scope: set[int] = set()
    intensifier_scope: set[int] = set()
    before_exclamation: set[int] = set()
    after_question: set[int] = set()
    for index, token in enumerate(tokens):
        if token in NEGATIONS:
            negation_scope.update(range(index + 1, min(index + 5, n_tokens)))
        if token in INTENSIFIERS:
            intensifier_scope.update(range(index + 1, min(index + 4, n_tokens)))
        if token == "!":
            before_exclamation.update(range(max(index - 5, 0), index))
        if token == "?":
            after_question.update(range(index + 1, min(index + 6, n_tokens)))

    def scoped(scope: set[int]) -> list[tuple[float, float, float]]:
        return [scores[index] for index in hit_positions if index in scope]  # type: ignore[misc]

    negated = scoped(negation_scope)
    row["ctx_negation_scope_hit_fraction"] = _fraction(len(negated), n_hits)
    row["ctx_negation_scope_positive_fraction"] = _fraction(sum(s[0] > 0.6 for s in negated), n_hits)
    row["ctx_negation_scope_negative_fraction"] = _fraction(sum(s[0] < 0.4 for s in negated), n_hits)
    row["ctx_negation_scope_valence_mean"] = _mean_or([s[0] for s in negated], 0.5)
    row["ctx_negation_scope_arousal_mean"] = _mean_or([s[1] for s in negated], 0.5)
    intensified = scoped(intensifier_scope)
    row["ctx_intensifier_scope_hit_fraction"] = _fraction(len(intensified), n_hits)
    row["ctx_intensifier_scope_magnitude_mean"] = _mean_or([abs(s[0] - 0.5) for s in intensified], 0.0)
    row["ctx_before_exclamation_arousal_mean"] = _mean_or([s[1] for s in scoped(before_exclamation)], 0.5)
    row["ctx_after_question_valence_mean"] = _mean_or([s[0] for s in scoped(after_question)], 0.5)

    pairs = mixed = 0
    for index in range(n_tokens - 1):
        left, right = scores[index], scores[index + 1]
        if left is None or right is None:
            continue
        pairs += 1
        if (left[0] < 0.4 and right[0] > 0.6) or (left[0] > 0.6 and right[0] < 0.4):
            mixed += 1
    row["ctx_mixed_valence_local_fraction"] = mixed / pairs if pairs else 0.0
    return row


def compute_frame(texts: pd.Series) -> pd.DataFrame:
    rows = [compute_features("" if pd.isna(text) else text) for text in texts]
    return pd.DataFrame(rows, columns=PORTABLE_COLUMNS, index=texts.index)


def fidelity(data_dir: Path, rows: int, seed: int) -> pd.DataFrame:
    """Compare recomputed features with the shipped columns on English rows."""
    frame = pd.read_csv(
        data_dir / "x_test_final.csv",
        usecols=["source", "clean_text", *PORTABLE_COLUMNS],
    )
    english = frame[frame["source"].isin(["uk_commons", "us_congress"])]
    sample = english.sample(n=min(rows, len(english)), random_state=seed)
    recomputed = compute_frame(sample["clean_text"])
    report = []
    for column in PORTABLE_COLUMNS:
        given = sample[column].to_numpy(dtype=np.float64)
        ours = recomputed[column].to_numpy(dtype=np.float64)
        correlation = (
            float(np.corrcoef(given, ours)[0, 1])
            if given.std() > 0 and ours.std() > 0
            else float("nan")
        )
        report.append(
            {
                "column": column,
                "corr": correlation,
                "mae": float(np.mean(np.abs(given - ours))),
                "given_std": float(given.std()),
                "transfer": column in TRANSFER_COLUMNS,
            }
        )
    return pd.DataFrame(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lexicon-dir", type=Path, default=Path("data/lexicons"))
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/portable_fidelity.csv"))
    args = parser.parse_args()
    set_lexicon(load_lexicon(args.lexicon_dir))
    report = fidelity(args.data_dir, args.rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)
    with pd.option_context("display.max_rows", None, "display.width", 160):
        print(report.round(4).to_string(index=False))
    print(json.dumps({"median_corr_transfer": float(report.loc[report.transfer, "corr"].median())}))


if __name__ == "__main__":
    main()
