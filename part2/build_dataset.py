"""Build one speech-level table for the 5 chambers (no text kept).

- assemblee / senat / uk_commons / us_congress: x_train_final + x_test_final
- it_camera: x_Italia (no id/source columns; ids are synthetic)

Every speech gets a topic (``topics.tag``) and a valence/arousal score from
the same yardstick: the mean of the dev-calibrated portable Ridge and LightGBM
EmoBank models (``outputs/emobank_portable``), which only read the
organizers' English-space features and so treat all chambers alike.
Predictions already written for train/test are reused; Italy is scored here.

    uv run python part2/build_dataset.py --workers 12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import topics  # noqa: E402

PORTABLE = Path("outputs/emobank_portable")
OUT = Path("part2/outputs")

STAT_COLUMNS = [
    "log_n_words",
    "nrc_V_mean",
    "nrc_A_mean",
    "exclamation_density",
    "question_density",
    "native_applause_cue",
    "native_laughter_cue",
    "native_interruption_cue",
    "native_exclamation_sentence_fraction",
    "en_pronoun_we_density",
    "en_pronoun_you_density",
    "en_pronoun_i_density",
    "en_confrontation_density",
    "en_cooperation_density",
    "en_thanks_density",
    "en_polite_address_density",
    "en_hedging_density",
    "en_certainty_density",
    "en_intensifier_density",
    "en_negation_density",
    "ctx_negative_high_arousal_fraction",
    "ctx_positive_high_arousal_fraction",
    "ctx_high_arousal_fraction",
    "ctx_valence_abs_adjacent_change",
    "ctx_arousal_abs_adjacent_change",
    "ctx_lexical_emotional_magnitude_mean",
]


def _tag_chunk(payload: tuple[list[str], list[str]]) -> list[tuple[str | None, float]]:
    texts, sources = payload
    return [topics.tag(t, topics.SOURCE_LANG[s]) for t, s in zip(texts, sources)]


def portable_scores(frame: pd.DataFrame, features: list[str], models: dict, calibration: dict) -> pd.DataFrame:
    X = frame[features].to_numpy(dtype=np.float64)
    out = {}
    for axis in ("valence", "arousal"):
        preds = []
        for name, model in models[axis].items():
            cal = calibration[axis][f"portable_{name}"]
            preds.append(model.predict(X) * cal["slope"] + cal["intercept"])
        out[axis] = np.mean(preds, axis=0)
    return pd.DataFrame(out, index=frame.index)


def existing_scores() -> pd.DataFrame:
    parts = []
    for split in ("train", "test"):
        pred = pd.read_csv(PORTABLE / f"{split}_pred.csv")
        parts.append(
            pd.DataFrame(
                {
                    "id": pred["id"],
                    "valence": pred[["portable_ridge_valence_cal", "portable_lgbm_valence_cal"]].mean(axis=1),
                    "arousal": pred[["portable_ridge_arousal_cal", "portable_lgbm_arousal_cal"]].mean(axis=1),
                }
            )
        )
    return pd.concat(parts).set_index("id")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunksize", type=int, default=40000)
    parser.add_argument("--max-chunks", type=int, default=None, help="debug: stop each file early")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    features = json.loads((PORTABLE / "features.json").read_text())["features"]
    models = joblib.load(PORTABLE / "models.joblib")
    calibration = json.loads((PORTABLE / "calibration.json").read_text())
    known = existing_scores()

    files = [
        ("data/x_train_final.csv", "competition"),
        ("data/x_test_final.csv", "competition"),
        ("data/x_Italia.csv", "italy"),
    ]
    frames = []
    start = time.time()
    with Pool(args.workers) as pool:
        for path, kind in files:
            base = ["clean_text", "date", *STAT_COLUMNS]
            usecols = base + (["id", "source"] if kind == "competition" else features)
            usecols = list(dict.fromkeys(usecols))
            reader = pd.read_csv(path, usecols=usecols, chunksize=args.chunksize, dtype={"date": str})
            offset = 0
            for i, chunk in enumerate(reader):
                if args.max_chunks is not None and i >= args.max_chunks:
                    break
                if kind == "italy":
                    chunk["source"] = "it_camera"
                    chunk["id"] = np.arange(offset, offset + len(chunk)) + 10_000_000
                    offset += len(chunk)
                    scores = portable_scores(chunk, features, models, calibration)
                else:
                    scores = known.reindex(chunk["id"].to_numpy())
                    scores.index = chunk.index
                texts = chunk["clean_text"].fillna("").tolist()
                sources = chunk["source"].tolist()
                step = max(1, len(texts) // args.workers)
                pieces = [(texts[j : j + step], sources[j : j + step]) for j in range(0, len(texts), step)]
                tagged = [t for part in pool.map(_tag_chunk, pieces) for t in part]
                out = chunk[["id", "source", "date", *STAT_COLUMNS]].copy()
                out["topic"] = [t for t, _ in tagged]
                out["topic_score"] = np.array([s for _, s in tagged], dtype=np.float32)
                out["valence"] = scores["valence"].to_numpy()
                out["arousal"] = scores["arousal"].to_numpy()
                for column in STAT_COLUMNS:
                    out[column] = out[column].astype(np.float32)
                frames.append(out)
                print(
                    f"{path} chunk {i} rows={len(out)} tagged={out['topic'].notna().mean():.1%} "
                    f"t={time.time() - start:.0f}s",
                    flush=True,
                )

    data = pd.concat(frames, ignore_index=True)
    data["year"] = pd.to_numeric(data["date"].str[:4], errors="coerce").astype("Int16")
    data.to_pickle(OUT / "speeches.pkl")
    print(data.groupby("source").agg(n=("id", "size"), tagged=("topic", lambda s: s.notna().mean())))
    print(f"wrote {OUT / 'speeches.pkl'} rows={len(data)}")


if __name__ == "__main__":
    main()
