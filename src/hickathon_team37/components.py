"""Freeze candidate blend components as submission-format files and register them.

Each component is a test-set vector per axis, written to
``outputs/components/<name>.csv`` (``id`` plus the two target columns, raw
scale; ``leaderboard_blend`` standardises every blend) and registered in
``leaderboard.json`` by md5, without a score.

Language-split copies (``<name>_fr`` / ``<name>_en``) keep the vector on one
language and hold it constant (that language's mean) on the other. Adding one
lets a blend weight French and English differently.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from hickathon_team37.embeddings import SOURCE_LANGUAGE
from hickathon_team37.leaderboard_blend import AXES, COLUMNS, DEFAULT_LEDGER, load_components, load_ledger, md5, save_ledger
from hickathon_team37.sentence_lexicon import COMPONENT_COLUMNS

COMPONENT_DIR = Path("outputs/components")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--portable-dir", type=Path, default=Path("outputs/emobank_portable"))
    parser.add_argument("--emobank-dir", type=Path, default=Path("outputs/emobank_w2v"))
    parser.add_argument("--bridge-dir", type=Path, default=Path("outputs/tfidf_bridge"))
    parser.add_argument("--sentence-lexicon", type=Path, default=COMPONENT_DIR / "sentence_lexicon_test.csv")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    return parser.parse_args()


def split_language(values: np.ndarray, french: np.ndarray) -> dict[str, np.ndarray]:
    result = {}
    for suffix, mask in (("fr", french), ("en", ~french)):
        vector = np.full(len(values), float(values[mask].mean()))
        vector[mask] = values[mask]
        result[suffix] = vector
    return result


def candidate_vectors(args: argparse.Namespace, ids: np.ndarray, french: np.ndarray, scored: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    def aligned(path: Path, columns: list[str]) -> pd.DataFrame:
        frame = pd.read_csv(path, usecols=["id", *columns]).set_index("id").reindex(ids)
        if frame.isna().all(axis=None):
            raise ValueError(f"no rows of {path} align with the submission ids")
        return frame

    portable = aligned(args.portable_dir / "test_pred.csv", [f"{m}_{a}" for m in ("lexicon", "portable_lgbm", "portable_ridge") for a in AXES])
    proxy = aligned(args.emobank_dir / "test_pred.csv", [f"emo_{m}_{a}" for m in ("emb", "tfidf") for a in AXES])
    bridge = aligned(args.bridge_dir / "test_pred.csv", [f"tfidf_bridge_{a}" for a in AXES])
    lexicon = aligned(args.sentence_lexicon, [c for pair in COMPONENT_COLUMNS.values() for c in pair])

    vectors: dict[str, dict[str, np.ndarray]] = {}
    for name in ("lexicon", "portable_lgbm", "portable_ridge"):
        vectors[f"v4_{name}"] = {axis: portable[f"{name}_{axis}"].to_numpy() for axis in AXES}
    vectors["v4_embedding"] = {axis: proxy[f"emo_emb_{axis}"].to_numpy() for axis in AXES}
    vectors["v4_tfidf"] = {
        axis: np.where(french, bridge[f"tfidf_bridge_{axis}"].to_numpy(), proxy[f"emo_tfidf_{axis}"].to_numpy()) for axis in AXES
    }
    for name, (v_column, a_column) in COMPONENT_COLUMNS.items():
        # Speeches without lexicon hits get the neutral 0.5, as the v1 proxy did.
        vectors[f"lex_{name}"] = {
            "valence": lexicon[v_column].fillna(0.5).to_numpy(),
            "arousal": lexicon[a_column].fillna(0.5).to_numpy(),
        }
    for name in ("old", "new"):
        vectors[name] = scored[name]

    for name in list(vectors):
        for suffix in ("fr", "en"):
            vectors[f"{name}_{suffix}"] = {axis: split_language(vectors[name][axis], french)[suffix] for axis in AXES}
    for name in ("old", "new"):
        del vectors[name]  # already registered as scored components
    for name, axes in vectors.items():
        for axis in AXES:
            if not np.isfinite(axes[axis]).all():
                raise ValueError(f"component {name} has non-finite {axis} values")
    return vectors


def main() -> None:
    args = parse_args()
    ledger = load_ledger(args.ledger)
    scored, ids = load_components(ledger)
    sources = pd.read_csv(args.data_dir / "x_test_final.csv", usecols=["id", "source"]).set_index("id").reindex(ids)["source"]
    french = (sources.map(SOURCE_LANGUAGE) == "fr").to_numpy()
    vectors = candidate_vectors(args, ids, french, {name: {axis: scored[axis][name] for axis in AXES} for name in ("old", "new")})

    COMPONENT_DIR.mkdir(parents=True, exist_ok=True)
    for name, axes in vectors.items():
        path = COMPONENT_DIR / f"{name}.csv"
        pd.DataFrame({"id": ids, **{COLUMNS[axis]: axes[axis] for axis in AXES}}).to_csv(path, index=False)
        ledger["components"][name] = {"file": str(path), "md5": md5(path), "note": "frozen test-set component"}
    save_ledger(ledger, args.ledger)
    print(f"registered {len(vectors)} components: {', '.join(sorted(vectors))}")


if __name__ == "__main__":
    main()
