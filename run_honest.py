from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hickathon_team37.metrics import ccc
from hickathon_team37.train_xgb import (
    AXIS_BY_TARGET,
    SUBMISSION_TARGETS,
    TARGET_COLUMNS_BY_VERSION,
    base_feature_columns,
    chunk_feature_columns,
    emo_feature_columns,
    load_reference,
    load_split,
    train_target,
    validate_sample_ids,
    validate_submission,
)

FRENCH_SOURCES = {"assemblee", "senat"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Honest grouped-validation pipeline for v1/v2/v3 pseudo-targets with "
            "optional embedding features, CCC calibration and direct-proxy blending."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--targets-dir", type=Path, default=Path("outputs/targets_v3"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument(
        "--from-predictions",
        type=Path,
        default=None,
        help="Reuse an existing train_xgb predictions.csv instead of retraining.",
    )
    parser.add_argument(
        "--target-version", choices=tuple(TARGET_COLUMNS_BY_VERSION), default="v3"
    )
    parser.add_argument("--embeddings-dir", type=Path, default=None)
    parser.add_argument("--calibration-json", type=Path, default=None)
    parser.add_argument("--cv-folds", type=int, default=1)
    parser.add_argument("--direct-weight", type=float, default=0.0)
    parser.add_argument("--blend-french", type=float, default=1.0)
    parser.add_argument("--blend-english", type=float, default=1.0)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=1000)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nthread", type=int, default=16)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-bin", type=int, default=256)
    parser.add_argument("--verbose-eval", type=int, default=0)
    args = parser.parse_args()
    for name in ("blend_french", "blend_english", "direct_weight"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1]")
    return args


def blend_with_doc(
    prediction: np.ndarray,
    document: np.ndarray,
    sources: np.ndarray,
    french_weight: float,
    english_weight: float,
) -> np.ndarray:
    blended = prediction.astype(np.float64).copy()
    for source in np.unique(sources):
        mask = sources == source
        pred = blended[mask]
        doc = np.asarray(document[mask], dtype=np.float64)
        if not np.isfinite(doc).all():
            doc = np.nan_to_num(doc, nan=float(np.nanmean(doc)))
        if doc.std() > 1e-8 and pred.std() > 1e-8:
            calibrated = (doc - doc.mean()) / doc.std() * pred.std() + pred.mean()
        else:
            calibrated = np.full_like(pred, pred.mean())
        weight = french_weight if source in FRENCH_SOURCES else english_weight
        blended[mask] = weight * pred + (1.0 - weight) * calibrated
    return np.clip(blended, 0.0, 1.0)


def main() -> None:
    args = parse_args()
    train_path = args.data_dir / "x_train_final.csv"
    test_path = args.data_dir / "x_test_final.csv"
    train_targets_path = args.targets_dir / "train_targets.csv"
    test_targets_path = args.targets_dir / "test_targets.csv"
    target_columns = TARGET_COLUMNS_BY_VERSION[args.target_version]

    train_header = pd.read_csv(train_path, nrows=0).columns.tolist()
    test_header = pd.read_csv(test_path, nrows=0).columns.tolist()
    if train_header != test_header:
        raise ValueError("Train and test feature schemas differ")

    test_frame = pd.read_csv(
        test_path,
        usecols=["id", "source", "nrc_V_mean", "nrc_A_mean"],
        nrows=args.max_rows,
    )
    test_targets = pd.read_csv(
        test_targets_path,
        usecols=["id", *target_columns],
        dtype={"id": "int64", **{column: "float32" for column in target_columns}},
        nrows=args.max_rows,
    )
    test_ids = test_frame["id"].to_numpy(dtype=np.int64)
    validate_sample_ids(args.data_dir / "y_test_zero.csv", test_ids, args.max_rows)
    if not np.array_equal(
        test_targets["id"].to_numpy(dtype=np.int64), test_ids
    ):
        raise ValueError("Test feature order changed while loading targets")
    sources = test_frame["source"].astype(str).to_numpy()
    actual = test_targets[list(target_columns)].to_numpy(dtype=np.float64)

    predictions: dict[str, np.ndarray] = {}
    metrics: dict[str, dict[str, object]] = {}
    reference = load_reference(args.calibration_json)
    feature_count: int | None = None
    if args.from_predictions is not None:
        loaded = pd.read_csv(args.from_predictions)
        if not np.array_equal(
            loaded["id"].to_numpy(dtype=np.int64), test_ids
        ):
            raise ValueError(
                f"Prediction IDs in {args.from_predictions} do not match the test set"
            )
        for target in target_columns:
            column = f"model_{target}"
            if column not in loaded:
                raise ValueError(
                    f"Missing column {column} in {args.from_predictions}"
                )
            predictions[target] = loaded[column].to_numpy(dtype=np.float64)
        print(f"loaded predictions from {args.from_predictions}", flush=True)
    else:
        base_features = base_feature_columns(train_path)
        chunk_features = chunk_feature_columns(train_targets_path, target_columns)
        emo_features = (
            emo_feature_columns(train_targets_path, target_columns)
            if args.target_version == "v3"
            else []
        )
        x_train, y_train, _, train_meta = load_split(
            train_path,
            train_targets_path,
            base_features,
            chunk_features,
            target_columns,
            emo_features,
            args.embeddings_dir,
            "train",
            args.max_rows,
            include_groups=True,
        )
        x_test, _, loaded_ids, _test_meta = load_split(
            test_path,
            test_targets_path,
            base_features,
            chunk_features,
            target_columns,
            emo_features,
            args.embeddings_dir,
            "test",
            args.max_rows,
            include_groups=False,
        )
        if not np.array_equal(loaded_ids, test_ids):
            raise ValueError("Test feature order changed while loading features")
        groups = (
            train_meta["source"].astype(str)
            + "\x1f"
            + train_meta["date"].astype(str)
        ).to_numpy()
        if len(np.unique(groups)) < 2:
            raise ValueError(
                "Grouped validation requires at least two source/date groups"
            )
        print(
            f"target={args.target_version} train={len(x_train)} test={len(x_test)} "
            f"features={x_train.shape[1]}",
            flush=True,
        )
        feature_count = int(x_train.shape[1])
        for index, target in enumerate(target_columns):
            axis_reference = reference[AXIS_BY_TARGET[target]] if reference else None
            predictions[target], metrics[target] = train_target(
                target,
                x_train,
                y_train[:, index],
                x_test,
                groups,
                train_meta,
                args,
                axis_reference,
            )

    if args.direct_weight > 0.0:
        for index, target in enumerate(target_columns):
            direct = test_targets[target].to_numpy(dtype=np.float64)
            predictions[target] = (
                (1.0 - args.direct_weight) * predictions[target]
                + args.direct_weight * direct
            )
        print(
            f"blended model with direct proxy weight={args.direct_weight}",
            flush=True,
        )

    if args.blend_french < 1.0 or args.blend_english < 1.0:
        doc_columns = {
            target_columns[0]: "nrc_V_mean",
            target_columns[1]: "nrc_A_mean",
        }
        for index, target in enumerate(target_columns):
            column = doc_columns.get(target)
            if column is None or column not in test_frame:
                continue
            predictions[target] = blend_with_doc(
                predictions[target],
                test_frame[column].to_numpy(dtype=np.float64),
                sources,
                args.blend_french,
                args.blend_english,
            )
        print(
            f"blended with nrc document means: FR={args.blend_french} "
            f"EN={args.blend_english}",
            flush=True,
        )

    for axis, target in enumerate(target_columns):
        pred = predictions[target]
        for source in sorted(np.unique(sources)):
            mask = sources == source
            print(
                f"  {target} {source}: ccc={ccc(pred[mask], actual[mask, axis]):.4f} "
                f"pred_mean={pred[mask].mean():.4f} pred_std={pred[mask].std():.4f} "
                f"target_mean={actual[mask, axis].mean():.4f} "
                f"target_std={actual[mask, axis].std():.4f}",
                flush=True,
            )

    submission = pd.DataFrame(
        {
            "id": test_ids,
            SUBMISSION_TARGETS[0]: predictions[target_columns[0]],
            SUBMISSION_TARGETS[1]: predictions[target_columns[1]],
        }
    )
    validate_submission(submission, test_ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    if args.predictions is not None:
        prediction_frame = pd.DataFrame(
            {
                "id": test_ids,
                "source": sources,
                "direct_target_valence": actual[:, 0],
                "direct_target_arousal": actual[:, 1],
                "model_valence": predictions[target_columns[0]],
                "model_arousal": predictions[target_columns[1]],
            }
        )
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        prediction_frame.to_csv(args.predictions, index=False)
    summary = {
        "target_version": args.target_version,
        "direct_weight": args.direct_weight,
        "calibration": bool(reference),
        "cv_folds": args.cv_folds,
        "features": feature_count,
        "reused_predictions": args.from_predictions is not None,
        "metrics": metrics,
    }
    with (args.output.parent / "honest_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
