"""Loading every input: competition CSVs, EmoBank, ParlaSent and the NRC bilingual list.

Row selection for sample runs happens here and only here (:func:`write_sample`),
so every stage sees exactly the same rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hickathon_team37.config import PipelineConfig
from hickathon_team37.text import embedding_tokens

SOURCE_LANGUAGE = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
FRENCH_SOURCES = {"assemblee", "senat"}
AXES = ("valence", "arousal")
SPLIT_FILES = {"train": "x_train_final.csv", "test": "x_test_final.csv"}
TEMPLATE_FILE = "y_test_zero.csv"
TEXT_COLUMNS = ("id", "source", "clean_text")
# ParlaSent's six sentiment classes, mapped to an ordinal 0..5 valence scale.
PARLASENT_ORDINAL = {"Negative": 0, "M_Negative": 1, "N_Neutral": 2, "P_Neutral": 3, "M_Positive": 4, "Positive": 5}


# --------------------------------------------------------------------------- inputs check


def required_inputs(cfg: PipelineConfig) -> list[Path]:
    lexicons = cfg.lexicon_dir
    return [
        cfg.data_dir / SPLIT_FILES["train"],
        cfg.data_dir / SPLIT_FILES["test"],
        cfg.data_dir / TEMPLATE_FILE,
        cfg.emobank_path,
        cfg.parlasent_dir / "ParlaSent_EN.jsonl",
        cfg.parlasent_dir / "ParlaSent_EN_test.jsonl",
        lexicons / "NRC-VAD-Lexicon-v2.1" / "NRC-VAD-Lexicon-v2.1" / "Unigrams" / "unigrams-NRC-VAD-Lexicon-v2.1.txt",
        lexicons / "NRC-VAD-Lexicon" / "NRC-VAD-Lexicon" / "NRC-VAD-Lexicon-ForVariousLanguages.txt",
        lexicons / "NRC-VAD-Lexicon" / "NRC-VAD-Lexicon" / "OneFilePerLanguage" / "French-NRC-VAD-Lexicon.txt",
    ]


def check_inputs(cfg: PipelineConfig) -> None:
    """Fail before any work starts if an input file is missing (see the README for downloads)."""
    missing = [str(path) for path in required_inputs(cfg) if not path.exists()]
    if missing:
        raise FileNotFoundError("missing input files (see README, 'Setup'):\n  " + "\n  ".join(missing))


# --------------------------------------------------------------------------- competition data


def first_positions(sources: pd.Series, n_rows: int) -> list[int]:
    """Positions of the first ``n_rows // n_sources`` rows of each source, in file order.

    The CSVs are sorted by source, so the first ``n`` rows overall would all be
    French (``assemblee``). Taking the first rows of each source keeps both
    languages, which the cross-lingual stages need.
    """
    per_source = n_rows // sources.nunique()
    frame = pd.DataFrame({"source": sources.to_numpy()})
    return frame.groupby("source", sort=False).head(per_source).index.tolist()


def write_sample(cfg: PipelineConfig, output_dir: Path) -> None:
    """Write the first ``n_rows // 4`` rows of each source of the train/test CSVs, plus the
    matching submission template, to ``output_dir``.

    Values are copied as raw strings, so stages read exactly the numbers of the full files.
    """
    assert cfg.n_rows is not None
    for split, name in SPLIT_FILES.items():
        # Two passes: the positions come from two light columns; then only those rows are parsed.
        index = pd.read_csv(cfg.data_dir / name, usecols=["id", "source"], dtype=str, keep_default_na=False)
        positions = first_positions(index["source"], cfg.n_rows)
        lines = {position + 1 for position in positions}  # line 0 is the header
        sample = pd.read_csv(
            cfg.data_dir / name, dtype=str, keep_default_na=False, skiprows=lambda line: line != 0 and line not in lines
        )
        if not sample["id"].tolist() == index["id"].iloc[positions].tolist():
            raise ValueError(f"sampled rows of {name} do not match their positions (multi-line records?)")
        sample.to_csv(output_dir / name, index=False)
        print(f"  kept the first rows of each source: {len(sample)} of {len(index)} rows from {name}", flush=True)
        if split == "test":
            template = pd.read_csv(cfg.data_dir / TEMPLATE_FILE, dtype=str, keep_default_na=False)
            template[template["id"].isin(set(sample["id"]))].to_csv(output_dir / TEMPLATE_FILE, index=False)


def competition_path(cfg: PipelineConfig, split: str) -> Path:
    return cfg.input_dir / SPLIT_FILES[split]


def competition_columns(cfg: PipelineConfig, split: str = "train") -> list[str]:
    """Header of a competition CSV."""
    return pd.read_csv(competition_path(cfg, split), nrows=0).columns.tolist()


def load_texts(cfg: PipelineConfig, split: str) -> pd.DataFrame:
    """``id``, ``source``, ``clean_text`` of a split, with the sources validated."""
    frame = pd.read_csv(
        competition_path(cfg, split), usecols=list(TEXT_COLUMNS), dtype={"id": "int64", "source": "string"}
    )
    if frame["source"].isna().any():
        raise ValueError(f"missing source values in {split}")
    unknown = sorted(set(frame["source"]) - set(SOURCE_LANGUAGE))
    if unknown:
        raise ValueError(f"unsupported sources in {split}: {unknown}")
    return frame


def load_columns(cfg: PipelineConfig, split: str, columns: list[str], **read_csv_options) -> pd.DataFrame:
    """Selected columns of a competition split."""
    return pd.read_csv(competition_path(cfg, split), usecols=columns, **read_csv_options)


def load_template(cfg: PipelineConfig) -> pd.DataFrame:
    """The submission template (``y_test_zero.csv``) for the rows being run."""
    return pd.read_csv(cfg.input_dir / TEMPLATE_FILE)


def is_french(sources: pd.Series) -> np.ndarray:
    return sources.map(SOURCE_LANGUAGE).eq("fr").to_numpy()


# --------------------------------------------------------------------------- labelled corpora


def load_emobank(path: Path) -> pd.DataFrame:
    """EmoBank sentences with valence/arousal rescaled from 1..5 to 0..1."""
    if not path.exists():
        raise FileNotFoundError(f"missing EmoBank corpus: {path}")
    frame = pd.read_csv(path)
    missing = {"split", "V", "A", "text"} - set(frame.columns)
    if missing:
        raise ValueError(f"EmoBank is missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=["split", "V", "A", "text"]).reset_index(drop=True)
    frame["valence"] = (frame["V"].astype(float) - 1.0) / 4.0
    frame["arousal"] = (frame["A"].astype(float) - 1.0) / 4.0
    frame["text"] = frame["text"].astype(str)
    return frame


def load_parlasent(directory: Path) -> dict[str, pd.DataFrame]:
    """ParlaSent UK Parliament sentences with ordinal sentiment ``y`` (0..5).

    ``train_pool`` uses the reconciled label and ``test_random`` the first
    annotator's (the test file has no reconciliation).
    """
    train = pd.read_json(directory / "ParlaSent_EN.jsonl", lines=True)
    train["y"] = train["reconciliation"].map(PARLASENT_ORDINAL)
    test = pd.read_json(directory / "ParlaSent_EN_test.jsonl", lines=True)
    test["y"] = test["annotator1"].map(PARLASENT_ORDINAL)
    return {
        "train_pool": train.dropna(subset=["y"]).reset_index(drop=True),
        "test_random": test.dropna(subset=["y"]).reset_index(drop=True),
    }


# --------------------------------------------------------------------------- bilingual dictionary


def load_anchor_pairs(lexicon_dir: Path) -> list[tuple[str, str]]:
    """Single-word (English, French) translation pairs from the multilingual NRC-VAD list.

    Used as Procrustes anchors to align the two Word2Vec spaces, and as a
    French -> English dictionary (:func:`build_french_to_english`).
    """
    path = lexicon_dir / "NRC-VAD-Lexicon" / "NRC-VAD-Lexicon" / "NRC-VAD-Lexicon-ForVariousLanguages.txt"
    if not path.exists():
        raise FileNotFoundError(f"missing bilingual NRC lexicon: {path}")
    frame = pd.read_csv(path, sep="\t", usecols=["English Word", "French"], dtype=str, low_memory=False)
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for english, french in frame.itertuples(index=False, name=None):
        if not isinstance(english, str) or not isinstance(french, str):
            continue
        english_tokens = embedding_tokens(english)
        french_tokens = embedding_tokens(french)
        if len(english_tokens) != 1 or len(french_tokens) != 1:
            continue
        pair = (english_tokens[0], french_tokens[0])
        if pair[0] == pair[1] or pair in seen:
            continue
        seen.add(pair)
        pairs.append(pair)
    return pairs


def build_french_to_english(lexicon_dir: Path) -> dict[str, str]:
    """French word -> English word (first translation listed), for the English TF-IDF models."""
    mapping: dict[str, str] = {}
    for english, french in load_anchor_pairs(lexicon_dir):
        mapping.setdefault(french, english)
    return mapping
