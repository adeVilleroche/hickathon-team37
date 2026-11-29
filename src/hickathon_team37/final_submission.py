"""Final submission: ensemble of pipeline versions, chosen per axis.

- Valence: an equal-weight average of the standardised v3 recipe and the v4
  (or v6) blend. Each version won part of valence on the leaderboard: v3
  overall (0.55 vs 0.50), through its native French lexicon. The 0.5 share is
  an a-priori equal weight, never tuned on scores.
- Arousal: the v4 (or v6) blend alone. It beat v3 by 0.13 on the leaderboard.

Both columns are rescaled to the EmoBank dev mean/std, the calibration used
since v3. No number here is derived from leaderboard scores beyond the choice
between whole versions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hickathon_team37.embeddings import SOURCE_LANGUAGE
from hickathon_team37.metrics import calibrate_to_reference
from hickathon_team37.v3_recipe import build as build_v3

SUBMISSION_COLUMNS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--v4-dir", type=Path, default=Path("outputs/targets_v4"), help="v4 or v6 blend output")
    parser.add_argument("--v3-lexicon", type=Path, default=Path("outputs/components/sentence_lexicon_test.csv"))
    parser.add_argument("--emobank-dir", type=Path, default=Path("outputs/emobank_w2v"))
    parser.add_argument("--valence-v3-share", type=float, default=0.5)
    parser.add_argument(
        "--valence-from",
        type=Path,
        default=None,
        help="test_targets.csv whose proxy_valence_v8 column replaces the valence ensemble (v8, ParlaSent-weighted)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/final"))
    return parser.parse_args()


def standardise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean()) / values.std()


def combine(v3: np.ndarray, v4: np.ndarray, share: float, reference: dict[str, float]) -> np.ndarray:
    mixed = share * standardise(v3) + (1.0 - share) * standardise(v4)
    return calibrate_to_reference(mixed, reference["mean"], reference["std"])


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.valence_v3_share <= 1.0:
        raise ValueError("--valence-v3-share must be in [0, 1]")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    template = pd.read_csv(args.data_dir / "y_test_zero.csv")
    ids = template["id"].to_numpy()
    sources = pd.read_csv(args.data_dir / "x_test_final.csv", usecols=["id", "source"]).set_index("id").reindex(ids)["source"]
    french = (sources.map(SOURCE_LANGUAGE) == "fr").to_numpy()
    reference = json.loads((args.emobank_dir / "calibration.json").read_text(encoding="utf-8"))["reference"]

    v4 = pd.read_csv(args.v4_dir / "test_targets.csv", usecols=["id", "proxy_valence_v4", "proxy_arousal_v4"]).set_index("id").reindex(ids)
    if v4.isna().any(axis=None):
        raise ValueError(f"{args.v4_dir} does not cover every test id")
    v3 = build_v3(ids, args.v3_lexicon, args.emobank_dir).set_index("id").reindex(ids)

    valence = combine(v3["proxy_valence_v3"].to_numpy(), v4["proxy_valence_v4"].to_numpy(), args.valence_v3_share, reference["valence"])
    if args.valence_from is not None:
        override = pd.read_csv(args.valence_from, usecols=["id", "proxy_valence_v8"]).set_index("id").reindex(ids)["proxy_valence_v8"]
        if override.isna().any():
            raise ValueError(f"{args.valence_from} does not cover every test id")
        valence = calibrate_to_reference(override.to_numpy(), reference["valence"]["mean"], reference["valence"]["std"])
    arousal = calibrate_to_reference(v4["proxy_arousal_v4"].to_numpy(), reference["arousal"]["mean"], reference["arousal"]["std"])
    submission = pd.DataFrame({"id": ids, SUBMISSION_COLUMNS["valence"]: valence, SUBMISSION_COLUMNS["arousal"]: arousal})

    if list(submission.columns) != list(template.columns) or submission.isna().any(axis=None):
        raise ValueError("submission does not match the y_test_zero.csv format")
    submission.to_csv(args.output_dir / "submission.csv", index=False)

    def r(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a, b)[0, 1])

    report = {
        "v4_dir": str(args.v4_dir),
        "valence_v3_share": args.valence_v3_share,
        "valence_from": str(args.valence_from) if args.valence_from else None,
        "reference": reference,
        "valence_r": {
            "final_vs_v3": r(valence, v3["proxy_valence_v3"].to_numpy()),
            "final_vs_v4": r(valence, v4["proxy_valence_v4"].to_numpy()),
            "v3_vs_v4_french": r(v3["proxy_valence_v3"].to_numpy()[french], v4["proxy_valence_v4"].to_numpy()[french]),
            "v3_vs_v4_english": r(v3["proxy_valence_v3"].to_numpy()[~french], v4["proxy_valence_v4"].to_numpy()[~french]),
        },
        "by_source": {
            str(source): {
                column: {"mean": float(submission.loc[mask, column].mean()), "std": float(submission.loc[mask, column].std())}
                for column in SUBMISSION_COLUMNS.values()
            }
            for source in sorted(sources.unique())
            for mask in [(sources == source).to_numpy()]
        },
    }
    (args.output_dir / "final_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["valence_r"], indent=2))
    print(f"wrote {args.output_dir / 'submission.csv'}")


if __name__ == "__main__":
    main()
