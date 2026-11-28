from __future__ import annotations

import argparse
import math
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import snowballstemmer

WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
SOURCE_LANGUAGE = {
    "assemblee": "fr",
    "senat": "fr",
    "uk_commons": "en",
    "us_congress": "en",
}
WINDOW_SIZE = 100
WEIGHTS = ("uniform", "len", "hit", "int", "sal", "rel")
TARGET_COLUMNS = ("proxy_valence", "proxy_arousal")
V2_TARGET_COLUMNS = ("proxy_valence_v2", "proxy_arousal_v2")
FR_STEMMER = snowballstemmer.stemmer("french")

# Cues for the v2, perception-oriented scorer. Single-token cues only; the
# tokenizer drops apostrophes, so "n'est" -> ["n", "est"] and "don't" -> ["don", "t"].
NEGATION_CUES = {
    "en": {
        "not",
        "no",
        "never",
        "none",
        "nobody",
        "nothing",
        "neither",
        "nor",
        "cannot",
        "without",
        "hardly",
        "barely",
        "scarcely",
        "t",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "cant",
        "wont",
    },
    "fr": {
        "ne",
        "n",
        "pas",
        "jamais",
        "rien",
        "personne",
        "aucun",
        "aucune",
        "nul",
        "nulle",
        "ni",
        "sans",
        "guere",
        "point",
    },
}
CONTRAST_CUES = {
    "en": {
        "but",
        "however",
        "yet",
        "although",
        "though",
        "nevertheless",
        "nonetheless",
        "whereas",
        "despite",
    },
    "fr": {
        "mais",
        "cependant",
        "pourtant",
        "toutefois",
        "neanmoins",
        "quoique",
        "malgre",
    },
}
INTENSIFIERS = {
    "en": {
        "very",
        "extremely",
        "deeply",
        "strongly",
        "utterly",
        "really",
        "absolutely",
        "completely",
        "totally",
    },
    "fr": {
        "tres",
        "extremement",
        "profondement",
        "fortement",
        "vraiment",
        "absolument",
        "completement",
    },
}
DOWNTONERS = {
    "en": {"slightly", "somewhat", "relatively", "partially", "barely", "hardly"},
    "fr": {"peu", "legerement", "relativement", "partiellement"},
}
NEGATION_SCOPE = {"en": 3, "fr": 4}
NEGATION_MIN_EXTREMITY = 0.08
CONTRAST_WEIGHT = 2.0
INTENSIFIER_GAIN = 1.5
INTENSIFIER_AROUSAL_GAIN = 1.2
DOWNTONER_GAIN = 0.6
DOWNTONER_AROUSAL_GAIN = 0.8
NEGATED_AROUSAL_GAIN = 0.5
V2_AROUSAL_PEAK_WEIGHT = 0.25

_EN_LEXICON: dict[str, tuple[float, float]] | None = None
_FR_LEXICON: dict[str, tuple[float, float]] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate chunk-level NRC lexicon pseudo-targets."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--lexicon-dir", type=Path, default=Path("data/lexicons"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/targets"))
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2000)
    return parser.parse_args()


@lru_cache(maxsize=200000)
def normalized_french(word: str) -> str:
    import unicodedata

    decomposed = unicodedata.normalize("NFD", word)
    stripped = "".join(
        char for char in decomposed if unicodedata.category(char) != "Mn"
    )
    return FR_STEMMER.stemWord(stripped.lower())


def load_english_lexicon(lexicon_dir: Path) -> dict[str, tuple[float, float]]:
    path = (
        lexicon_dir
        / "NRC-VAD-Lexicon-v2.1"
        / "NRC-VAD-Lexicon-v2.1"
        / "Unigrams"
        / "unigrams-NRC-VAD-Lexicon-v2.1.txt"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing English lexicon: {path}")
    lexicon: dict[str, tuple[float, float]] = {}
    with path.open(encoding="utf-8", errors="ignore") as handle:
        next(handle, None)
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            try:
                valence = (float(parts[1]) + 1.0) / 2.0
                arousal = (float(parts[2]) + 1.0) / 2.0
            except ValueError:
                continue
            lexicon[parts[0].lower()] = (valence, arousal)
    return lexicon


def load_french_lexicon(lexicon_dir: Path) -> dict[str, tuple[float, float]]:
    path = (
        lexicon_dir
        / "NRC-VAD-Lexicon"
        / "NRC-VAD-Lexicon"
        / "OneFilePerLanguage"
        / "French-NRC-VAD-Lexicon.txt"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing French lexicon: {path}")
    lexicon: dict[str, tuple[float, float]] = {}
    with path.open(encoding="utf-8", errors="ignore") as handle:
        next(handle, None)
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            try:
                valence = float(parts[1])
                arousal = float(parts[2])
            except ValueError:
                continue
            lexicon[normalized_french(parts[4])] = (valence, arousal)
    return lexicon


def init_worker(lexicon_dir: str) -> None:
    global _EN_LEXICON, _FR_LEXICON
    directory = Path(lexicon_dir)
    _EN_LEXICON = load_english_lexicon(directory)
    _FR_LEXICON = load_french_lexicon(directory)


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text)


def sentence_chunks(text: str) -> list[str]:
    return [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]


def window_chunks(tokens: list[str]) -> list[list[str]]:
    return [
        tokens[start : start + WINDOW_SIZE]
        for start in range(0, len(tokens), WINDOW_SIZE)
    ]


def score_tokens(
    tokens: list[str], language: str
) -> tuple[float, float, int, int, float, float] | None:
    lexicon = _FR_LEXICON if language == "fr" else _EN_LEXICON
    if lexicon is None:
        raise RuntimeError("Lexicon worker not initialized")
    matched = [
        lexicon.get(normalized_french(token) if language == "fr" else token.lower())
        for token in tokens
    ]
    scores = [score for score in matched if score is not None]
    if not scores:
        return None

    n_words = len(tokens)
    n_hits = len(scores)
    valence = float(np.mean([score[0] for score in scores]))
    arousal = float(np.mean([score[1] for score in scores]))
    intensity = float(
        np.mean([math.hypot(score[0] - 0.5, score[1] - 0.5) for score in scores])
    )
    return valence, arousal, n_words, n_hits, intensity, n_hits / max(n_words, 1)


def _strip_accents(value: str) -> str:
    import unicodedata

    decomposed = unicodedata.normalize("NFD", value)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def _cue_lookup(cues: set[str]) -> set[str]:
    return {_strip_accents(cue.lower()) for cue in cues}


def modified_token_scores(
    tokens: list[str], language: str
) -> list[tuple[float, float, float]]:
    """Lexicon scores after negation, contrast and intensity modifiers.

    Returns ``(valence, arousal, weight)`` per matched token. Valence is
    flipped around 0.5 inside negation scope; intensifiers/downtoners scale
    score extremity; tokens after the last contrast cue receive extra weight.
    """
    lexicon = _FR_LEXICON if language == "fr" else _EN_LEXICON
    if lexicon is None:
        raise RuntimeError("Lexicon worker not initialized")
    normalized = [_strip_accents(token.lower()) for token in tokens]
    raw = [
        lexicon.get(normalized_french(token) if language == "fr" else token.lower())
        for token in tokens
    ]
    n = len(tokens)
    negation = _cue_lookup(NEGATION_CUES[language])
    contrast = _cue_lookup(CONTRAST_CUES[language])
    intensifiers = _cue_lookup(INTENSIFIERS[language])
    downtoners = _cue_lookup(DOWNTONERS[language])
    cues = negation | contrast | intensifiers | downtoners

    # Cue words are grammatical operators, not sentiment carriers in context.
    raw = [None if token in cues else score for token, score in zip(normalized, raw)]

    def first_sentiment_word(
        start: int, stop: int, require_extreme: bool
    ) -> int | None:
        for offset in range(start, min(stop, n)):
            score = raw[offset]
            if score is None:
                continue
            if require_extreme and abs(score[0] - 0.5) < NEGATION_MIN_EXTREMITY:
                continue
            return offset
        return None

    negated: set[int] = set()
    intensified: set[int] = set()
    downtoned: set[int] = set()
    last_contrast = -1
    scope = NEGATION_SCOPE[language]
    for index, token in enumerate(normalized):
        if token in negation:
            target = first_sentiment_word(index + 1, index + 1 + scope, True)
            if target is not None:
                negated.add(target)
        if token in contrast:
            last_contrast = index
        if token in intensifiers or token in downtoners:
            target = first_sentiment_word(index + 1, index + 3, False)
            if target is not None:
                (intensified if token in intensifiers else downtoned).add(target)

    scores: list[tuple[float, float, float]] = []
    for index, score in enumerate(raw):
        if score is None:
            continue
        valence, arousal = score
        if index in negated:
            valence = 1.0 - valence
            arousal = 0.5 + NEGATED_AROUSAL_GAIN * (arousal - 0.5)
        if index in intensified:
            valence = 0.5 + INTENSIFIER_GAIN * (valence - 0.5)
            arousal = 0.5 + INTENSIFIER_AROUSAL_GAIN * (arousal - 0.5)
        elif index in downtoned:
            valence = 0.5 + DOWNTONER_GAIN * (valence - 0.5)
            arousal = 0.5 + DOWNTONER_AROUSAL_GAIN * (arousal - 0.5)
        weight = (
            CONTRAST_WEIGHT if last_contrast >= 0 and index > last_contrast else 1.0
        )
        scores.append(
            (min(max(valence, 0.0), 1.0), min(max(arousal, 0.0), 1.0), weight)
        )
    return scores


def score_tokens_v2(
    tokens: list[str], language: str
) -> tuple[float, float, int, int, float, float] | None:
    scores = modified_token_scores(tokens, language)
    if not scores:
        return None
    weights = np.asarray([score[2] for score in scores], dtype=np.float64)
    total = float(np.sum(weights))
    n_words = len(tokens)
    n_hits = len(scores)
    valence = float(
        np.sum(np.asarray([score[0] for score in scores]) * weights) / total
    )
    arousal = float(
        np.sum(np.asarray([score[1] for score in scores]) * weights) / total
    )
    intensity = float(
        np.sum(
            np.asarray([math.hypot(score[0] - 0.5, score[1] - 0.5) for score in scores])
            * weights
        )
        / total
    )
    return valence, arousal, n_words, n_hits, intensity, n_hits / max(n_words, 1)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    if total <= 0:
        return float(np.mean(values))
    return float(np.sum(values * weights) / total)


def weighted_std(values: np.ndarray, weights: np.ndarray) -> float:
    mean = weighted_mean(values, weights)
    total = float(np.sum(weights))
    if total <= 0:
        return float(np.std(values))
    variance = float(np.sum(weights * (values - mean) ** 2) / total)
    return math.sqrt(max(variance, 0.0))


def aggregate_chunks(
    chunks: list[tuple[float, float, int, int, float, float]],
    prefix: str,
) -> dict[str, float]:
    result: dict[str, float] = {}
    if not chunks:
        for weight in WEIGHTS:
            result[f"{prefix}_{weight}_V"] = float("nan")
            result[f"{prefix}_{weight}_A"] = float("nan")
        for suffix in ("std_hit_V", "std_hit_A", "q90_V", "q90_A"):
            result[f"{prefix}_{suffix}"] = float("nan")
        result.update(
            {
                f"{prefix}_n_chunks": 0.0,
                f"{prefix}_total_words": 0.0,
                f"{prefix}_total_hits": 0.0,
                f"{prefix}_coverage": 0.0,
            }
        )
        return result

    valence = np.asarray([chunk[0] for chunk in chunks], dtype=np.float64)
    arousal = np.asarray([chunk[1] for chunk in chunks], dtype=np.float64)
    words = np.asarray([chunk[2] for chunk in chunks], dtype=np.float64)
    hits = np.asarray([chunk[3] for chunk in chunks], dtype=np.float64)
    intensity = np.asarray([chunk[4] for chunk in chunks], dtype=np.float64)
    coverage = np.asarray([chunk[5] for chunk in chunks], dtype=np.float64)

    weight_map = {
        "uniform": np.ones_like(hits),
        "len": words,
        "hit": hits,
        "int": hits * intensity,
        "sal": hits * intensity * (0.5 + coverage),
        "rel": hits * coverage,
    }
    for name, weights in weight_map.items():
        result[f"{prefix}_{name}_V"] = weighted_mean(valence, weights)
        result[f"{prefix}_{name}_A"] = weighted_mean(arousal, weights)

    result[f"{prefix}_std_hit_V"] = weighted_std(valence, hits)
    result[f"{prefix}_std_hit_A"] = weighted_std(arousal, hits)
    result[f"{prefix}_q90_V"] = float(np.quantile(valence, 0.9))
    result[f"{prefix}_q90_A"] = float(np.quantile(arousal, 0.9))
    total_words = float(np.sum(words))
    total_hits = float(np.sum(hits))
    result.update(
        {
            f"{prefix}_n_chunks": float(len(chunks)),
            f"{prefix}_total_words": total_words,
            f"{prefix}_total_hits": total_hits,
            f"{prefix}_coverage": total_hits / max(total_words, 1.0),
        }
    )
    return result


def build_row(identifier: int, source: str, text: str) -> dict[str, float | int | str]:
    try:
        language = SOURCE_LANGUAGE[source]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported source {source!r}; add an explicit language mapping"
        ) from exc

    sentences = [tokenize(sentence) for sentence in sentence_chunks(text)]
    sentence_scores = [
        score
        for tokens in sentences
        if (score := score_tokens(tokens, language)) is not None
    ]
    sentence_scores_v2 = [
        score
        for tokens in sentences
        if (score := score_tokens_v2(tokens, language)) is not None
    ]
    window_scores = [
        score
        for window in window_chunks(tokenize(text))
        if (score := score_tokens(window, language)) is not None
    ]

    row: dict[str, float | int | str] = {"id": identifier, "source": source}
    row.update(aggregate_chunks(sentence_scores, "sent"))
    row.update(aggregate_chunks(window_scores, "win100"))
    row.update(aggregate_chunks(sentence_scores_v2, "sentv2"))

    sentence_valence = float(row["sent_hit_V"])
    sentence_arousal = float(row["sent_hit_A"])
    has_hits = math.isfinite(sentence_valence)
    row["proxy_valence"] = sentence_valence if has_hits else 0.5
    row["proxy_arousal"] = sentence_arousal if has_hits else 0.5

    v2_valence = float(row["sentv2_len_V"])
    v2_arousal = float(row["sentv2_len_A"])
    v2_has_hits = math.isfinite(v2_valence) and math.isfinite(v2_arousal)
    if v2_has_hits:
        peak = float(row["sentv2_q90_A"])
        row["proxy_valence_v2"] = v2_valence
        row["proxy_arousal_v2"] = (
            1.0 - V2_AROUSAL_PEAK_WEIGHT
        ) * v2_arousal + V2_AROUSAL_PEAK_WEIGHT * peak
    else:
        row["proxy_valence_v2"] = 0.5
        row["proxy_arousal_v2"] = 0.5

    row["has_lexicon_hits"] = float(has_hits)
    return row


def process_batch(
    batch: list[tuple[int, str, str]],
) -> pd.DataFrame:
    return pd.DataFrame(
        [build_row(identifier, source, text) for identifier, source, text in batch]
    )


def records_from_frame(frame: pd.DataFrame) -> list[tuple[int, str, str]]:
    ordered = frame[["id", "source", "clean_text"]]
    return [
        (int(identifier), str(source), "" if pd.isna(text) else str(text))
        for identifier, source, text in ordered.itertuples(index=False, name=None)
    ]


def build_targets_file(
    input_path: Path,
    output_path: Path,
    args: argparse.Namespace,
) -> None:
    required = {"id", "source", "clean_text"}
    header = set(pd.read_csv(input_path, nrows=0).columns)
    missing = required - header
    if missing:
        raise ValueError(f"Missing required columns in {input_path}: {sorted(missing)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrote_header = False
    processed = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(args.lexicon_dir),),
    ) as executor:
        for frame in pd.read_csv(
            input_path,
            usecols=["id", "source", "clean_text"],
            chunksize=args.batch_size,
            nrows=args.max_rows,
        ):
            records = records_from_frame(frame)
            batches = [
                records[start : start + args.batch_size]
                for start in range(0, len(records), args.batch_size)
            ]
            for result in executor.map(process_batch, batches):
                result.to_csv(
                    output_path,
                    mode="a" if wrote_header else "w",
                    header=not wrote_header,
                    index=False,
                )
                wrote_header = True
            processed += len(records)
            print(f"{input_path.name}: processed {processed} rows", flush=True)

    if not wrote_header:
        raise ValueError(f"No rows found in {input_path}")


def main() -> None:
    args = parse_args()
    if args.workers < 1 or args.batch_size < 1:
        raise ValueError("--workers and --batch-size must be positive")

    for input_name, output_name in (
        ("x_train_final.csv", "train_targets.csv"),
        ("x_test_final.csv", "test_targets.csv"),
    ):
        build_targets_file(
            args.data_dir / input_name,
            args.output_dir / output_name,
            args,
        )
    print(f"Wrote pseudo-targets to {args.output_dir}")


if __name__ == "__main__":
    main()
