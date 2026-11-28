from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hickathon_team37.metrics import calibrate_to_reference

V3_TARGET_COLUMNS = ("proxy_valence_v3", "proxy_arousal_v3")
AXES = (("valence", "V"), ("arousal", "A"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Blend NRC lexicon pseudo-targets with EmoBank TF-IDF and "
            "cross-lingual Word2Vec predictions into v3 pseudo-targets."
        )
    )
    parser.add_argument(
        "--lexicon-targets-dir", type=Path, default=Path("outputs/v2_targets")
    )
    parser.add_argument("--emobank-dir", type=Path, default=Path("outputs/emobank"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/targets_v3"))
    parser.add_argument("--weight-lexicon", type=float, default=0.4)
    parser.add_argument("--weight-embedding", type=float, default=0.25)
    parser.add_argument("--weight-tfidf", type=float, default=0.35)
    parser.add_argument("--coverage-floor", type=float, default=0.15)
    parser.add_argument(
        "--calibrate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rescale blended proxies to the EmoBank dev mean/std.",
    )
    return parser.parse_args()


def load_lexicon_targets(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing lexicon targets: {path}")
    frame = pd.read_csv(path)
    for column in ("proxy_valence_v2", "proxy_arousal_v2"):
        if column not in frame:
            raise ValueError(f"Missing {column} in {path}")
    if "sent_coverage" not in frame:
        frame["sent_coverage"] = 1.0
    return frame


def load_emobank_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing EmoBank predictions: {path}")
    frame = pd.read_csv(path)
    required = {
        "id",
        "emo_emb_valence_cal",
        "emo_emb_arousal_cal",
        "emo_tfidf_valence_cal",
        "emo_tfidf_arousal_cal",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing EmoBank columns in {path}: {sorted(missing)}")
    return frame.drop(columns=[column for column in ("source",) if column in frame])


def load_reference(emobank_dir: Path) -> dict[str, dict[str, float]]:
    path = emobank_dir / "calibration.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing calibration file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["reference"]


def blend_axis(
    frame: pd.DataFrame,
    axis: str,
    args: argparse.Namespace,
    reference: dict[str, float] | None = None,
) -> pd.Series:
    lexicon_values = frame[f"proxy_{axis}_v2"].to_numpy(dtype=np.float64)
    if reference is not None:
        lexicon_values = calibrate_to_reference(
            lexicon_values, reference["mean"], reference["std"]
        )
    coverage = frame["sent_coverage"].to_numpy(dtype=np.float64)
    reliability = np.clip(coverage / max(args.coverage_floor, 1e-6), 0.0, 1.0)
    suffix = "_cal" if reference is not None else ""
    if f"emo_emb_{axis}{suffix}" not in frame:
        suffix = "_cal" if f"emo_emb_{axis}_cal" in frame else ""
    embedding = frame[f"emo_emb_{axis}{suffix}"].to_numpy(dtype=np.float64)
    tfidf = frame[f"emo_tfidf_{axis}{suffix}"].to_numpy(dtype=np.float64)
    tfidf_valid = np.isfinite(tfidf)

    lexicon_finite = np.isfinite(lexicon_values)
    embedding_finite = np.isfinite(embedding)

    weight_lexicon = args.weight_lexicon * reliability
    weight_lexicon = np.where(lexicon_finite, weight_lexicon, 0.0)
    weight_embedding = np.where(
        embedding_finite, np.full_like(embedding, args.weight_embedding), 0.0
    )
    weight_tfidf = np.where(
        tfidf_valid, np.full_like(tfidf, args.weight_tfidf), 0.0
    )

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


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = load_reference(args.emobank_dir)

    for split in ("train", "test"):
        lexicon = load_lexicon_targets(
            args.lexicon_targets_dir / f"{split}_targets.csv"
        )
        emobank = load_emobank_predictions(
            args.emobank_dir / f"{split}_pred.csv"
        )
        merged = lexicon.merge(emobank, on="id", how="left", validate="one_to_one")
        if len(merged) != len(lexicon):
            raise ValueError(f"EmoBank merge changed the row count for {split}")
        if merged["emo_emb_valence_cal"].isna().all():
            raise ValueError("EmoBank merge produced no aligned rows")

        output = merged.copy()
        for axis, _ in AXES:
            blended = blend_axis(
                merged,
                axis,
                args,
                reference[axis] if args.calibrate else None,
            )
            output[f"proxy_{axis}_v3_raw"] = blended
            if args.calibrate:
                stats = reference[axis]
                output[f"proxy_{axis}_v3"] = calibrate_to_reference(
                    blended.to_numpy(), stats["mean"], stats["std"]
                )
            else:
                output[f"proxy_{axis}_v3"] = blended.to_numpy()
        if output[list(V3_TARGET_COLUMNS)].isna().any().any():
            raise ValueError(f"Non-finite v3 targets in {split}")

        output.to_csv(args.output_dir / f"{split}_targets.csv", index=False)
        summary = {
            "rows": len(output),
            "reference": reference,
            "weights": {
                "lexicon": args.weight_lexicon,
                "embedding": args.weight_embedding,
                "tfidf": args.weight_tfidf,
            },
            "calibrate": bool(args.calibrate),
            "targets": {
                axis: {
                    "mean": float(output[f"proxy_{axis}_v3"].mean()),
                    "std": float(output[f"proxy_{axis}_v3"].std()),
                }
                for axis, _ in AXES
            },
        }
        with (args.output_dir / f"{split}_summary.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(summary, handle, indent=2)
        print(
            f"{split}: rows={len(output)} "
            + " ".join(
                f"{axis}_mean={output[f'proxy_{axis}_v3'].mean():.4f} "
                f"std={output[f'proxy_{axis}_v3'].std():.4f}"
                for axis, _ in AXES
            ),
            flush=True,
        )
    print(f"Wrote v3 targets to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
