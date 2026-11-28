from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit

from hickathon_team37.lexicon_targets import SOURCE_LANGUAGE, TARGET_COLUMNS

META_COLUMNS = ("id", "clean_text", "date", "source")
SUBMISSION_TARGETS = ("valence_chunks_weighted_mean", "arousal_chunks_weighted_mean")
DIRECT_LABEL_FEATURES = {"sent_hit_V", "sent_hit_A"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train regressors to reproduce lexicon-generated pseudo-targets."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--targets-dir", type=Path, default=Path("outputs/targets"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--sample-submission", type=Path, default=Path("data/y_test_zero.csv"))
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-rounds", type=int, default=1000)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nthread", type=int, default=16)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-bin", type=int, default=256)
    parser.add_argument("--verbose-eval", type=int, default=50)
    return parser.parse_args()


def regression_metrics(
    prediction: np.ndarray, actual: np.ndarray
) -> dict[str, float | None]:
    error = prediction - actual
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(r2_score(actual, prediction)) if len(actual) >= 2 else None,
    }


def validation_diagnostics(
    prediction: np.ndarray,
    actual: np.ndarray,
    metadata: pd.DataFrame,
    axis: str,
) -> dict[str, object]:
    diagnostics: dict[str, object] = {
        "direct_aggregate_identity": {
            "rmse": 0.0,
            "mae": 0.0,
            "note": "The proxy target is defined by this aggregate; this is not an independent benchmark.",
        },
        "by_source": {},
        "by_lexicon_coverage": {},
        "weighting_sensitivity": {},
    }

    by_source: dict[str, dict[str, float | int]] = {}
    for source in sorted(metadata["source"].astype(str).unique()):
        mask = metadata["source"].astype(str).to_numpy() == source
        by_source[source] = {
            "n": int(mask.sum()),
            **regression_metrics(prediction[mask], actual[mask]),
        }
    diagnostics["by_source"] = by_source

    coverage = metadata["sent_coverage"].to_numpy(dtype=np.float64)
    coverage_bins = pd.cut(
        coverage,
        bins=[-1e-8, 0.0, 0.1, 0.25, 0.5, 1.0 + 1e-8],
        labels=["0", "(0,0.1]", "(0.1,0.25]", "(0.25,0.5]", "(0.5,1]"],
        include_lowest=True,
    )
    by_coverage: dict[str, dict[str, float | int]] = {}
    for coverage_bin in coverage_bins.categories:
        mask = np.asarray(coverage_bins == coverage_bin)
        if mask.any():
            by_coverage[str(coverage_bin)] = {
                "n": int(mask.sum()),
                **regression_metrics(prediction[mask], actual[mask]),
            }
    diagnostics["by_lexicon_coverage"] = by_coverage

    alternatives: dict[str, dict[str, float | int]] = {}
    for weight in ("uniform", "len", "int", "rel"):
        column = f"sent_{weight}_{axis}"
        values = metadata[column].to_numpy(dtype=np.float64)
        valid = np.isfinite(values)
        if valid.any():
            alternatives[weight] = {
                "n": int(valid.sum()),
                "mae_vs_hit_proxy": float(np.mean(np.abs(values[valid] - actual[valid]))),
                "rmse_vs_hit_proxy": float(
                    np.sqrt(np.mean((values[valid] - actual[valid]) ** 2))
                ),
            }
    diagnostics["weighting_sensitivity"] = alternatives
    return diagnostics


def base_feature_columns(data_path: Path) -> list[str]:
    columns = pd.read_csv(data_path, nrows=0).columns.tolist()
    features = [column for column in columns if column not in META_COLUMNS]
    if not features:
        raise ValueError(f"No numeric features found in {data_path}")
    return features


def chunk_feature_columns(target_path: Path) -> list[str]:
    columns = pd.read_csv(target_path, nrows=0).columns.tolist()
    features = [
        column
        for column in columns
        if column.startswith(("sent_", "win100_"))
        and column not in DIRECT_LABEL_FEATURES
    ]
    if not features:
        raise ValueError(f"No chunk features found in {target_path}")
    return features


def load_split(
    data_path: Path,
    target_path: Path,
    base_features: list[str],
    chunk_features: list[str],
    max_rows: int | None,
    include_groups: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    data_columns = ["id", "source"] + (["date"] if include_groups else []) + base_features
    data_dtype: dict[str, str] = {column: "float32" for column in base_features}
    data_dtype.update({"id": "int64", "source": "string"})
    if include_groups:
        data_dtype["date"] = "string"
    frame = pd.read_csv(
        data_path,
        usecols=data_columns,
        dtype=data_dtype,
        nrows=max_rows,
    )

    target_columns = ["id", *TARGET_COLUMNS, *chunk_features]
    target_dtype = {
        column: "float32"
        for column in (*TARGET_COLUMNS, *chunk_features)
    }
    target_dtype["id"] = "int64"
    targets = pd.read_csv(
        target_path,
        usecols=target_columns,
        dtype=target_dtype,
        nrows=max_rows,
    )
    if len(frame) != len(targets) or not np.array_equal(
        frame["id"].to_numpy(), targets["id"].to_numpy()
    ):
        raise ValueError(f"IDs or row order do not match between {data_path} and {target_path}")
    if targets[list(TARGET_COLUMNS)].isna().any().any():
        raise ValueError(f"Non-finite pseudo-targets found in {target_path}")
    if not np.isfinite(targets[list(TARGET_COLUMNS)].to_numpy()).all():
        raise ValueError(f"Non-finite pseudo-targets found in {target_path}")

    unknown_sources = sorted(set(frame["source"].dropna()) - set(SOURCE_LANGUAGE))
    if unknown_sources:
        raise ValueError(f"Unsupported sources in {data_path}: {unknown_sources}")
    if frame["source"].isna().any():
        raise ValueError(f"Missing source values in {data_path}")

    source_features = np.column_stack(
        [
            frame["source"].eq(source).to_numpy(dtype=np.float32)
            for source in sorted(SOURCE_LANGUAGE)
        ]
    )
    base_values = frame[base_features].to_numpy(dtype=np.float32, copy=True)
    chunk_values = targets[chunk_features].to_numpy(dtype=np.float32, copy=True)
    features = np.column_stack((base_values, chunk_values, source_features))
    labels = targets[list(TARGET_COLUMNS)].to_numpy(dtype=np.float32, copy=True)
    ids = frame["id"].to_numpy(dtype=np.int64, copy=True)
    metadata = frame[["source", "date"]].copy() if include_groups else frame[["source"]].copy()
    metadata["sent_coverage"] = targets["sent_coverage"].to_numpy(dtype=np.float32)
    for weight in ("uniform", "len", "int", "rel"):
        column = f"sent_{weight}_{'V'}"
        arousal_column = f"sent_{weight}_{'A'}"
        metadata[column] = targets[column].to_numpy(dtype=np.float32)
        metadata[arousal_column] = targets[arousal_column].to_numpy(dtype=np.float32)
    return features, labels, ids, metadata


def make_matrix(
    data: np.ndarray,
    nthread: int,
    max_bin: int,
    label: np.ndarray | None = None,
    ref: xgb.QuantileDMatrix | None = None,
) -> xgb.QuantileDMatrix:
    return xgb.QuantileDMatrix(
        data,
        label=label,
        nthread=nthread,
        max_bin=max_bin,
        ref=ref,
    )


def train_target(
    target: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    groups: np.ndarray,
    metadata: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, object]]:
    params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "max_depth": args.max_depth,
        "eta": args.learning_rate,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 1.0,
        "max_bin": args.max_bin,
        "nthread": args.nthread,
        "seed": args.seed,
        "eval_metric": "rmse",
        "verbosity": 1,
    }

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=args.val_fraction,
        random_state=args.seed,
    )
    train_idx, valid_idx = next(splitter.split(x_train, y_train, groups))
    dtrain = make_matrix(
        x_train[train_idx], args.nthread, args.max_bin, label=y_train[train_idx]
    )
    dvalid = make_matrix(
        x_train[valid_idx],
        args.nthread,
        args.max_bin,
        label=y_train[valid_idx],
        ref=dtrain,
    )

    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=args.max_rounds,
        evals=[(dvalid, "valid")],
        early_stopping_rounds=args.early_stopping_rounds,
        verbose_eval=args.verbose_eval,
    )
    best_iteration = booster.best_iteration
    if best_iteration is None:
        best_iteration = args.max_rounds - 1
    rounds = best_iteration + 1

    valid_prediction = np.clip(
        booster.predict(dvalid, iteration_range=(0, rounds)), 0.0, 1.0
    )
    actual = y_train[valid_idx]
    metrics: dict[str, object] = regression_metrics(valid_prediction, actual)
    metrics["best_iteration"] = int(best_iteration)
    metrics["mean_baseline_rmse"] = float(
        np.sqrt(np.mean((actual - float(np.mean(y_train[train_idx]))) ** 2))
    )
    axis = "V" if target == "proxy_valence" else "A"
    metrics["validation_diagnostics"] = validation_diagnostics(
        valid_prediction, actual, metadata.iloc[valid_idx].reset_index(drop=True), axis
    )

    del dtrain, dvalid, booster
    gc.collect()

    dfull = make_matrix(x_train, args.nthread, args.max_bin, label=y_train)
    dtest = make_matrix(x_test, args.nthread, args.max_bin, ref=dfull)
    booster = xgb.train(
        params=params,
        dtrain=dfull,
        num_boost_round=rounds,
        evals=[],
        verbose_eval=False,
    )
    prediction = np.clip(booster.predict(dtest), 0.0, 1.0)
    metrics["refit_rounds"] = int(rounds)
    r2_value = metrics["r2"]
    r2_display = "n/a" if r2_value is None else f"{r2_value:.5f}"
    print(
        f"{target}: pseudo-label RMSE={metrics['rmse']:.5f} "
        f"MAE={metrics['mae']:.5f} R2={r2_display} "
        f"mean-baseline RMSE={metrics['mean_baseline_rmse']:.5f}"
    )

    del dfull, dtest, booster
    gc.collect()
    return prediction, metrics


def validate_sample_ids(
    sample_path: Path, test_ids: np.ndarray, max_rows: int | None
) -> None:
    if not sample_path.exists():
        raise FileNotFoundError(f"Missing sample submission: {sample_path}")
    required = ["id", *SUBMISSION_TARGETS]
    header = pd.read_csv(sample_path, nrows=0).columns.tolist()
    missing_columns = set(required) - set(header)
    if missing_columns:
        raise ValueError(
            f"Sample submission is missing required columns: {sorted(missing_columns)}"
        )
    sample = pd.read_csv(sample_path, usecols=["id"], nrows=max_rows)
    if not np.array_equal(test_ids, sample["id"].to_numpy(dtype=np.int64)):
        raise ValueError(
            f"Test IDs/order do not match the sample submission {sample_path}"
        )


def validate_submission(
    submission: pd.DataFrame, expected_ids: np.ndarray
) -> None:
    required = ["id", *SUBMISSION_TARGETS]
    if submission.columns.tolist() != required:
        raise ValueError(f"Unexpected submission columns: {submission.columns.tolist()}")
    if submission["id"].duplicated().any() or not np.array_equal(
        submission["id"].to_numpy(dtype=np.int64), expected_ids
    ):
        raise ValueError("Submission IDs are duplicated, missing, or out of order")
    values = submission[list(SUBMISSION_TARGETS)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Submission contains non-finite target values")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("Submission target values must be in [0, 1]")


def main() -> None:
    args = parse_args()
    train_path = args.data_dir / "x_train_final.csv"
    test_path = args.data_dir / "x_test_final.csv"
    train_targets_path = args.targets_dir / "train_targets.csv"
    test_targets_path = args.targets_dir / "test_targets.csv"

    train_header = pd.read_csv(train_path, nrows=0).columns.tolist()
    test_header = pd.read_csv(test_path, nrows=0).columns.tolist()
    if train_header != test_header:
        raise ValueError("Train and test feature schemas differ")
    base_features = base_feature_columns(train_path)
    chunk_features = chunk_feature_columns(train_targets_path)
    train_target_header = pd.read_csv(train_targets_path, nrows=0).columns.tolist()
    test_target_header = pd.read_csv(test_targets_path, nrows=0).columns.tolist()
    missing_chunk_features = set(chunk_features) - set(test_target_header)
    if missing_chunk_features:
        raise ValueError(
            f"Chunk features missing from test pseudo-targets: {sorted(missing_chunk_features)}"
        )
    for path, header in (
        (train_targets_path, train_target_header),
        (test_targets_path, test_target_header),
    ):
        missing_targets = set(TARGET_COLUMNS) - set(header)
        if missing_targets:
            raise ValueError(
                f"Pseudo-target columns missing from {path}: {sorted(missing_targets)}"
            )

    x_train, y_train, _, train_meta = load_split(
        train_path,
        train_targets_path,
        base_features,
        chunk_features,
        args.max_rows,
        include_groups=True,
    )
    x_test, _, test_ids, test_meta = load_split(
        test_path,
        test_targets_path,
        base_features,
        chunk_features,
        args.max_rows,
        include_groups=False,
    )
    validate_sample_ids(args.sample_submission, test_ids, args.max_rows)

    groups = (
        train_meta["source"].astype(str) + "\x1f" + train_meta["date"].astype(str)
    ).to_numpy()
    if len(np.unique(groups)) < 2:
        raise ValueError("Grouped validation requires at least two source/date groups")
    print(
        f"Train rows: {len(x_train)}; test rows: {len(x_test)}; "
        f"numeric features: {x_train.shape[1]}"
    )

    predictions: dict[str, np.ndarray] = {}
    metrics: dict[str, dict[str, object]] = {}
    for index, target in enumerate(TARGET_COLUMNS):
        predictions[target], metrics[target] = train_target(
            target,
            x_train,
            y_train[:, index],
            x_test,
            groups,
            train_meta,
            args,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    test_targets = pd.read_csv(
        test_targets_path,
        usecols=["id", *TARGET_COLUMNS],
        dtype={"id": "int64", **{column: "float32" for column in TARGET_COLUMNS}},
        nrows=args.max_rows,
    )
    predictions_frame = pd.DataFrame(
        {
            "id": test_ids,
            "direct_proxy_valence": test_targets["proxy_valence"],
            "direct_proxy_arousal": test_targets["proxy_arousal"],
            "model_proxy_valence": predictions["proxy_valence"],
            "model_proxy_arousal": predictions["proxy_arousal"],
        }
    )
    predictions_frame.to_csv(args.output_dir / "predictions.csv", index=False)
    submission_frame = pd.DataFrame(
        {
            "id": test_ids,
            SUBMISSION_TARGETS[0]: predictions["proxy_valence"],
            SUBMISSION_TARGETS[1]: predictions["proxy_arousal"],
        }
    )
    validate_submission(submission_frame, test_ids)
    submission_frame.to_csv(args.output_dir / "submission.csv", index=False)

    summary = {
        "target_definition": (
            "Sentence-chunk NRC lexicon hit-weighted means; neutral 0.5 when no "
            "lexicon terms match."
        ),
        "validation_interpretation": (
            "Metrics measure reproduction of generated pseudo-targets, not "
            "agreement with human sentiment labels."
        ),
        "features": int(x_train.shape[1]),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "targets": list(TARGET_COLUMNS),
        "metrics": metrics,
        "validation_groups": len(np.unique(groups)),
        "test_sources": int(test_meta["source"].nunique()),
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Wrote predictions and submission to {args.output_dir}")


if __name__ == "__main__":
    main()
