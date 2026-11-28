from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

from hickathon_team37.lexicon_targets import (
    SOURCE_LANGUAGE,
    TARGET_COLUMNS,
    V2_TARGET_COLUMNS,
)
from hickathon_team37.train_xgb import META_COLUMNS, make_matrix, regression_metrics

SUBMISSION_TARGETS = ("valence_chunks_weighted_mean", "arousal_chunks_weighted_mean")
FRENCH_SOURCES = {"assemblee", "senat"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Corrected XGBoost pipeline with v1/v2 lexicon targets and English blend."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--targets-dir", type=Path, default=Path("outputs/targets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--feature-mode", choices=("all", "base"), default="all")
    parser.add_argument("--target-version", choices=("v1", "v2"), default="v1")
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
    for name in ("blend_french", "blend_english"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1]")
    return args


def ccc(prediction: np.ndarray, actual: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    mean_p = float(prediction.mean())
    mean_a = float(actual.mean())
    var_p = float(prediction.var())
    var_a = float(actual.var())
    cov = float(np.mean((prediction - mean_p) * (actual - mean_a)))
    return 2.0 * cov / (var_p + var_a + (mean_p - mean_a) ** 2 + 1e-12)


def load_frame(
    path: Path, base_features: list[str], max_rows: int | None, with_date: bool
) -> pd.DataFrame:
    columns = ["id", "source"] + (["date"] if with_date else []) + base_features
    dtypes: dict[str, str] = {column: "float32" for column in base_features}
    dtypes.update({"id": "int64", "source": "string"})
    if with_date:
        dtypes["date"] = "string"
    return pd.read_csv(path, usecols=columns, dtype=dtypes, nrows=max_rows)


def load_targets(
    path: Path,
    target_columns: tuple[str, ...],
    chunk_features: list[str],
    max_rows: int | None,
) -> pd.DataFrame:
    columns = ["id", *target_columns, *chunk_features]
    dtypes: dict[str, str] = {
        column: "float32" for column in (*target_columns, *chunk_features)
    }
    dtypes["id"] = "int64"
    return pd.read_csv(path, usecols=columns, dtype=dtypes, nrows=max_rows)


def build_matrix(
    frame: pd.DataFrame,
    targets: pd.DataFrame,
    base_features: list[str],
    chunk_features: list[str],
    source_names: list[str],
) -> np.ndarray:
    parts = [frame[base_features].to_numpy(dtype=np.float32)]
    if chunk_features:
        parts.append(targets[chunk_features].to_numpy(dtype=np.float32))
    parts.append(
        np.column_stack(
            [
                frame["source"].eq(source).to_numpy(dtype=np.float32)
                for source in source_names
            ]
        )
    )
    return np.column_stack(parts)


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


def train_target(
    target: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    groups: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, float | int]]:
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
        n_splits=1, test_size=args.val_fraction, random_state=args.seed
    )
    train_index, valid_index = next(splitter.split(x_train, y_train, groups))
    dtrain = make_matrix(
        x_train[train_index], args.nthread, args.max_bin, label=y_train[train_index]
    )
    dvalid = make_matrix(
        x_train[valid_index],
        args.nthread,
        args.max_bin,
        label=y_train[valid_index],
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
    rounds = args.max_rounds if best_iteration is None else best_iteration + 1
    valid_prediction = np.clip(
        booster.predict(dvalid, iteration_range=(0, rounds)), 0.0, 1.0
    )
    metrics = regression_metrics(valid_prediction, y_train[valid_index])
    metrics["rounds"] = int(rounds)
    metrics["best_iteration"] = int(best_iteration) if best_iteration is not None else -1
    del dtrain, dvalid, booster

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
    print(
        f"{target}: RMSE={metrics['rmse']:.5f} MAE={metrics['mae']:.5f} "
        f"R2={metrics['r2']:.5f} rounds={rounds}",
        flush=True,
    )
    del dfull, dtest, booster
    return prediction, metrics


def main() -> None:
    args = parse_args()
    train_path = args.data_dir / "x_train_final.csv"
    test_path = args.data_dir / "x_test_final.csv"
    train_targets_path = args.targets_dir / "train_targets.csv"
    test_targets_path = args.targets_dir / "test_targets.csv"
    target_columns = V2_TARGET_COLUMNS if args.target_version == "v2" else TARGET_COLUMNS

    train_header = pd.read_csv(train_path, nrows=0).columns.tolist()
    test_header = pd.read_csv(test_path, nrows=0).columns.tolist()
    if train_header != test_header:
        raise ValueError("Train and test feature schemas differ")
    base_features = [column for column in train_header if column not in META_COLUMNS]

    train_target_header = pd.read_csv(train_targets_path, nrows=0).columns.tolist()
    missing_targets = set(target_columns) - set(train_target_header)
    if missing_targets:
        raise ValueError(
            f"Missing target columns in {train_targets_path}: {sorted(missing_targets)}"
        )
    if args.feature_mode == "all":
        chunk_features = [
            column
            for column in train_target_header
            if column.startswith(("sent_", "win100_"))
        ]
    else:
        chunk_features = []
    missing_chunks = set(chunk_features) - set(
        pd.read_csv(test_targets_path, nrows=0).columns
    )
    if missing_chunks:
        raise ValueError(f"Chunk features missing from test targets: {sorted(missing_chunks)}")

    print(
        f"mode={args.feature_mode} target={args.target_version} "
        f"base={len(base_features)} chunk={len(chunk_features)}",
        flush=True,
    )
    train_frame = load_frame(train_path, base_features, args.max_rows, True)
    test_frame = load_frame(test_path, base_features, args.max_rows, False)
    train_targets = load_targets(
        train_targets_path, target_columns, chunk_features, args.max_rows
    )
    test_targets = load_targets(
        test_targets_path, target_columns, chunk_features, args.max_rows
    )
    if len(train_frame) != len(train_targets) or not np.array_equal(
        train_frame["id"].to_numpy(), train_targets["id"].to_numpy()
    ):
        raise ValueError("Train IDs/order do not match between features and targets")
    if len(test_frame) != len(test_targets) or not np.array_equal(
        test_frame["id"].to_numpy(), test_targets["id"].to_numpy()
    ):
        raise ValueError("Test IDs/order do not match between features and targets")
    if not np.isfinite(train_targets[list(target_columns)].to_numpy()).all():
        raise ValueError("Non-finite training targets")

    source_names = sorted(SOURCE_LANGUAGE)
    x_train = build_matrix(
        train_frame, train_targets, base_features, chunk_features, source_names
    )
    x_test = build_matrix(
        test_frame, test_targets, base_features, chunk_features, source_names
    )
    labels = train_targets[list(target_columns)].to_numpy(dtype=np.float32)
    groups = (
        train_frame["source"].astype(str) + "\x1f" + train_frame["date"].astype(str)
    ).to_numpy()
    print(
        f"train={len(x_train)} test={len(x_test)} features={x_train.shape[1]}",
        flush=True,
    )

    predictions: dict[str, np.ndarray] = {}
    metrics: dict[str, dict[str, float | int]] = {}
    for index, target in enumerate(target_columns):
        predictions[target], metrics[target] = train_target(
            target, x_train, labels[:, index], x_test, groups, args
        )

    sources = test_frame["source"].astype(str).to_numpy()
    if args.blend_french < 1.0 or args.blend_english < 1.0:
        doc_valence = (
            test_frame["nrc_V_mean"].to_numpy(dtype=np.float64)
            if "nrc_V_mean" in test_frame
            else None
        )
        doc_arousal = (
            test_frame["nrc_A_mean"].to_numpy(dtype=np.float64)
            if "nrc_A_mean" in test_frame
            else None
        )
        if doc_valence is not None:
            predictions[target_columns[0]] = blend_with_doc(
                predictions[target_columns[0]],
                doc_valence,
                sources,
                args.blend_french,
                args.blend_english,
            )
        if doc_arousal is not None:
            predictions[target_columns[1]] = blend_with_doc(
                predictions[target_columns[1]],
                doc_arousal,
                sources,
                args.blend_french,
                args.blend_english,
            )
        print(
            f"blended with nrc document means: FR={args.blend_french} EN={args.blend_english}",
            flush=True,
        )

    actual = test_targets[list(target_columns)].to_numpy(dtype=np.float64)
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
            "id": test_frame["id"].to_numpy(dtype=np.int64),
            SUBMISSION_TARGETS[0]: predictions[target_columns[0]],
            SUBMISSION_TARGETS[1]: predictions[target_columns[1]],
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    if args.predictions is not None:
        prediction_frame = pd.DataFrame(
            {
                "id": test_frame["id"].to_numpy(dtype=np.int64),
                "source": sources,
                "direct_target_valence": actual[:, 0],
                "direct_target_arousal": actual[:, 1],
                "model_valence": predictions[target_columns[0]],
                "model_arousal": predictions[target_columns[1]],
            }
        )
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        prediction_frame.to_csv(args.predictions, index=False)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
